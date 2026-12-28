# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The four device kernels of the cuML random forest: histogram, split
scoring, node partition, leaf.

Reference:
`cpp/src/decisiontree/batched-levelalgo/kernels/builder_kernels_impl.cuh`
at rapidsai/cuml `v26.08.00` (`265b9da6a0e75dbef071a3168398b993a5ff6f0e`),
checked out read-only at `~/CascadeProjects/upstream/cuml-v26.08.00`.
The reference file is 470 lines; every construct in it is either implemented below with
a `builder_kernels_impl.cuh:<line>` citation or named in the deviation
block as declined with a price.

WHAT THIS FILE IS. `builder.cuh` is a control plane -- it pops a batch of
nodes, decides a grid, and copies splits back to the host. Everything that
actually reads the dataset is here, in four kernels that run in this order
per level:

  1. `buildHistogramsKernel`   (`:285-352`)  one launch per column round
  2. `findBestSplitsKernel`    (`:353-393`)  one launch per column round
  3. `launchNodeSplitKernel`   (`:144-212`)  once, after the last round
  4. `leafKernel`              (`:213-241`)  once, at the end of the tree

THE ONE STRUCTURAL THING WORTH KNOWING BEFORE READING. Step 3 is a FUSED
segmented scan and not a sequence of passes. Their input is a transform
iterator that gathers `row_ids` and evaluates the split predicate, their
keys are a transform iterator over `workload_info[slot / TPB].nodeid`, and
their output is a `tabulate_output_iterator` wrapping
`NodeSplitPartitionWriter` -- so `partition_row_ids` is SCATTERED during
the scan. Their own comment at `:196-199` says exactly that: "the scan
output is a tabulated writer, so partition_row_ids is populated during the
scan rather than by a second scatter kernel". `core/scan_by_key.mojo`
exists to keep that true here, and its `key` / `load` / `store` are their
three iterators. Nothing between phase 1 and phase 3 materialises a row
list.

AND THE ONE ARITHMETIC THING. Their scan operator (`:40-46`) is

    {lhs.left_count + rhs.left_count, rhs.valid_row, rhs.goes_left}

which sums the left operand's count into the right operand's FLAGS. It is
associative and it is not commutative, and both halves of that sentence
are load-bearing: associativity is what lets the scan be blocked at all,
and the right-hand flags are what make the last slot of a segment carry
the segment's own side rather than its predecessor's.

================= DEVIATION BLOCK (whole file) =================

DEVIATION 103. NO DYNAMIC SHARED MEMORY. Their two shared-memory kernels
take a runtime byte count (`extern __shared__ char smem[]`,
`:220-221` and `:297-298`, sized by `launchBuildHistogramsKernel`'s
`split_smem_config.histogram_dynamic_smem_size` at `:398` and by
`launchLeafKernel`'s `smem_size` at `:252`). Mojo 1.0's
`stack_allocation[..., address_space = AddressSpace.SHARED]` is STATIC:
the slot count is a comptime expression. Resolved in three parts.

--- 103a. THE HISTOGRAM BLOB IS A COMPTIME 16 KiB CARVE-OUT ---------
REFERENCE: one `char[]` of exactly
`max_n_bins * num_outputs * sizeof(BinT) + max_n_bins * sizeof(DataT)
 + sizeof(BinT) + sizeof(DataT)` bytes (`builder.cuh:526-533`).
HERE: one comptime `stack_allocation[SMEM_BIN_SLOTS, BinT, SHARED]`,
with `SMEM_BIN_SLOTS` defaulting to
`TUNABLE_SPLIT_HISTOGRAM_DYNAMIC_SMEM_LIMIT_BYTES // size_of[BinT]()`,
and the quantile copy carved out of its tail exactly as theirs is.
WHY THE DEFAULT IS THEIR CONSTANT AND NOT THIS LAPTOP'S 32 KiB:
`builder.cuh:163` sets
`tunable_split_histogram_dynamic_smem_limit_bytes = 16 * 1024` and
`builder.cuh:545-547` sends any configuration ABOVE it to the global
path regardless of how much shared memory the device has. 16 KiB is below
every row of `checks/kernel_matrix.column_shared_limit`, so their
dispatch is already vendor-independent and the constant is kept
rather than re-derived from a queried budget.
IS THE BLOB BIG ENOUGH FOR EVERY CONFIGURATION THEY SEND TO SHARED? Yes,
and it is arithmetic rather than hope. They take the shared arm only when
  hist_bytes + quant_bytes + size_of[BinT] + size_of[DataT] <= 16384,
i.e. `hist_bytes + quant_bytes <= 16384 - size_of[BinT] - size_of[DataT]`.
The blob holds `floor(16384 / size_of[BinT]) * size_of[BinT]` bytes,
which is at least `16384 - size_of[BinT] + 1`. For the four bins
(`size_of[BinT]` is 4, 8, 8 and 12) that is 16384, 16384, 16384 and 16380
against required maxima of 16376, 16372, 16372 and 16368. Their
`sizeof(BinT) + sizeof(DataT)` alignment padding is what buys the margin;
DEVIATION 120 in `builder_kernels.mojo` already recorded that the padding
is kept and not dropped, and this is where that pays.
THE QUANTILE CARVE-OUT NEEDS NO `alignPointer`. Their `alignPointer`
(`builder_kernels.cuh:60-64`) rounds a `char*` up to `sizeof(OutT)`. Here
the blob's base is `BinT`-aligned by construction and the carve-out is at
`histogram_len` WHOLE BinT slots, so the quantile pointer is a multiple of
`size_of[BinT]()` from a `BinT`-aligned base. `size_of[BinT]()` is 4, 8, 8
or 12 and `align_of[DataT]()` is 4, so every one of those offsets is
already `DataT`-aligned and the round-up is the identity. This is the same
conclusion DEVIATION 120 reached, re-derived at the one site that carves.
PRICE: the shared arm reserves 16 KiB of threadgroup memory whatever the
actual histogram size, instead of the exact `histogram_dynamic_smem_size`.
Their own heuristic already permits exactly that worst case -- a
configuration at 16383 bytes takes the shared arm -- so no configuration
becomes unschedulable that was schedulable for them. What it does cost is
occupancy on the SMALL configurations, where they would have asked for a
few hundred bytes and we ask for 16 KiB. Measuring that is out of scope
this round (no timing may be taken), so it is recorded as an OPEN item:
if it matters, the fix is a second comptime instantiation at a smaller
`SMEM_BIN_SLOTS`, which is a parameter the launcher already exposes.

--- 103b. `use_global_memory_histogram` BECOMES A COMPTIME PARAMETER -
REFERENCE: a `bool` KERNEL ARGUMENT (`:294`), branched on at `:322` and
`:346`, so one instantiation serves both arms.
HERE: a comptime `USE_GLOBAL_MEMORY_HISTOGRAM` parameter, so the two arms
are two instantiations and the launcher picks between them on the SAME
runtime `SharedMemoryConfig.use_global_memory_histogram` their launcher
passes down. The dispatch decision is unchanged, byte for byte; only the
moment it is taken moves from inside the kernel to the launch site.
REASON: `stack_allocation` is unconditional at kernel scope, so a single
instantiation would reserve the 16 KiB blob on the GLOBAL arm too, which
is the arm that exists precisely because the histogram does not fit.
Reserving it there would make the fallback worse than the path it is
falling back from.
PRICE: two kernel objects instead of one, i.e. two entries in the
compiled binary per (objective, bin, TPB) tuple. Zero at runtime, zero in
value, and both arms are separately named and separately checked in
`ensemble/checks/builder_kernels_check.mojo` -- an opt-in path is an
unchecked path, so neither of these is opt-in.

--- 103c. THE LEAF HISTOGRAM IS A COMPTIME CAP ---------------------
REFERENCE: `smem_size = sizeof(BinT) * dataset.num_outputs`
(`builder.cuh:654`), a runtime product.
HERE: `LEAF_SMEM_BIN_SLOTS`, comptime, defaulting (since DEVIATION
1894) to `LEAF_SMEM_MAX_OUTPUTS` = 1024 slots -- 4 KiB for the integer
classification bin -- instead of the 16 KiB
`TUNABLE_SPLIT_HISTOGRAM_DYNAMIC_SMEM_LIMIT_BYTES // size_of[BinT]()`
it shipped with, which reserved the whole histogram tunable for a
kernel whose need is `sizeof(BinT) * num_outputs` (8-28 bytes at the
default configs). Their `smem_size` argument is still ACCEPTED by
`launch_leaf_kernel`, so the caller's arithmetic is unchanged and the
two files still diff, and it is asserted against the cap at launch
rather than silently ignored -- a caller asking for more slots than the
instantiation holds gets an error and not a corrupted leaf.
PRICE: a regression tree (`num_outputs == 1`) still reserves the cap
rather than `sizeof(BinT)` bytes, now 1024 slots rather than 16 KiB;
and a forest with more than 1024 classes must instantiate a larger
`LEAF_SMEM_BIN_SLOTS` explicitly (it raises by name, as >4096 classes
already did under the old default).

DEVIATION 127. NO 64-BIT INTEGER ATOMIC. `countLocalLeftKernel` ends
(`:79-81`) with

    atomicAdd(reinterpret_cast<unsigned long long*>(&splits[nid].local_nLeft),
              static_cast<unsigned long long>(block_count));

`Atomic.fetch_add` on a `UInt64` is a hard COMPILE error on Apple GPU
(measured, `ensemble/checks/atomic_width_probe.mojo`), so the 64-bit
atomic cannot be written as the reference writes it. Resolved as a 32-bit shadow counter.

WHAT WAS DONE. A device array `local_nleft` of `Int32`, one slot per work
item, is zeroed by `reset_local_left_counts_kernel` alongside their
`splits[idx].local_nLeft = 0`; `count_local_left_kernel` adds into it
through `core/block_reduce.block_flush_count_i32`, which is that flush,
their `block_count > 0` guard included; and a third kernel,
`publish_local_left_counts_kernel`, widens each slot back into
`splits[idx].local_nLeft` before the partition scan reads it at `:113`.
The field keeps its Int64 width, so `builder.cuh:103`'s host-side
`narrow_cast<std::size_t>(split.local_nLeft)` reads exactly what theirs
reads.

WHY 32 BITS IS EXACT AND NOT A NARROWING. `local_nLeft` counts rows of ONE
node's instance range that go left. That range is a slice of
`dataset.row_ids`, whose length is `n_sampled_rows`, declared `IdxT`
(`dataset.h:32`) with `IdxT = int` in every RF instantiation cuML
compiles. A value that cannot exceed 2^31-1 cannot overflow an Int32. The
64-bit width is headroom their own index type forbids them from using --
the same argument `bins.mojo` DEVIATION 101a makes for the bin counter,
and it is the same bound.

THE BLOCK REDUCTION IS ALSO NARROWED, and for a second reason. Theirs is
`cub::BlockReduce<std::int64_t, TPB>` (`:59`). Ours is
`block_reduce_sum[DType.int32, TPB]`. The summand is 0 or 1 (`:76-77`) and
there are `TPB` of them, so the block sum is bounded by TPB -- 128 in
every cuML launch -- and Int32 is exact by construction rather than by the
range argument above. The additional reason to narrow is that a 64-bit
`warp.sum` is a 64-bit shuffle, which this repository has not established
on all three columns; a 32-bit one it has.

PRICE, counted in launches and bytes because no timing may be taken this
round:
  * ONE EXTRA KERNEL LAUNCH per `launch_node_split_kernel`
    (`publish_local_left_counts_kernel`), grid
    `ceil(n_work_items / 128)`, which for a batch of nodes is one or two
    blocks. Their sequence is 3 launches (reset, count, copy-back) plus a
    device scan; ours is 4 plus a three-phase scan.
  * `4 * n_work_items` BYTES of scratch, allocated once by the caller in
    `NodeSplitScratch` and reused every level, never per launch.
  * ONE EXTRA READ AND WRITE of `n_work_items` counters. `n_work_items`
    is a node batch, not a row count.
  * ZERO CHANGE IN VALUE at every reachable input.

DEVIATION 128. A MOJO STRUCT IS REFUSED AS A KERNEL ARGUMENT unless it
conforms to `std.builtin.device_passable.DevicePassable`, which cannot
currently be satisfied from outside the stdlib. `Dataset`, `Quantiles`,
the objective and `NodeSplitPartitionWriter` are all passed BY VALUE into
their kernels (`:57-58`, `:287-293`, `:355-361`, `:216-217`, `:195-199`).
Two consequences, both structural, both priced.

--- 128a. ARGUMENTS TRAVEL IN A ONE-ELEMENT DEVICE BUFFER ----------
The dataset, the quantiles and the objective are packed into one plain
struct (`HistogramArgs`, `FindBestSplitsArgs`, `LeafArgs`,
`NodeSplitArgs`), written once into a `size_of[Args]()`-byte device
buffer, and the kernel loads it in its first line. This is the pattern
`core/scan_by_key.upload_device_functor` already established and priced
(its DEVIATION 115b); `DeviceArgs` below is the same mechanism with a
`Copyable & Deinitable` bound instead of `TrivialRegisterPassable`,
because `DatasetView` and `Quantiles` are `Copyable, Movable` and the
compiler requires the explicit `Deinitable` for a struct field of a
generic parameter type.
PRICE: one device allocation of `size_of[Args]()` bytes and one
host-to-device copy of the same size PER UPLOAD, plus one uniform
(therefore broadcast, therefore cached) global load per thread. The
buffers are owned by the CALLER (`DeviceArgs`, `NodeSplitScratch`) and
reused every level, because a kernel inside a tree builder must not
allocate. No value changes. If a later toolchain documents
`DevicePassable` for user structs, every `argsp[unsafe_offset=0]`
becomes a plain parameter and no caller moves.

DEVIATION 1893 (2026-08-26). THE UPLOAD MOVES TO THE CALLER'S CADENCE.
This block used to read "per launcher call": every launcher re-packed
and re-copied the ~130-byte blob on every call, i.e. once per COLUMN
BLOCK for the two split kernels. The blob's contents are constant
within a sampling round -- the only field that moves between rounds is
`dataset.n_sampled_cols` (`builder.cuh:439-440`) -- so `builder.mojo`
now uploads once per round (histogram, find-best), once per batch
(node split) and once per tree (leaf), and each launcher takes the
DEVICE POINTER instead of a `DeviceArgs` to fill. cuML has no upload
at all (the structs ride the launch parameter block, `:286-295`), so
fewer copies is strictly closer to theirs; the kernels' output bytes
cannot move because the bytes READ are identical. The second half of
the same deviation narrows every kernel prologue: instead of
materializing the whole blob (`var args = argsp[...].copy()` plus one
`.copy()` per member, pinning the full struct in registers), each
kernel binds `ref args` and copies or loads ONLY the fields it reads
-- which is what their by-value parameters cost after the compiler
drops the dead ones. Per-kernel notes sit at each prologue.

--- 128b. THE SCAN FUNCTOR DUPLICATES FOUR `Dataset` FIELDS --------
`core/scan_by_key.ScanByKeyOps` requires `TrivialRegisterPassable`,
because its functor is copied into shared memory and into registers.
`DatasetView` is `Copyable, Movable` and cannot be a field of a trivial
struct. `NodeSplitPartitionOps` therefore carries `data`, `row_stride`,
`col_stride` and `row_ids` directly -- the only four fields their
partition path reads -- plus a two-line `value()` that is
`dataset.h:40-44` verbatim.
PRICE: one duplicated accessor, which must not drift from `dataset.mojo`.
Zero in value: same four fields, same two `Int64` casts, same product and
sum. Recorded as a MERGE-TIME item -- if `DatasetView` ever becomes
`TrivialRegisterPassable`, the four fields and the accessor delete and the
struct holds a `DatasetView` again.

DEVIATION 129. TRAIT PLUMBING FOR WHAT C++ GETS FROM DUCK TYPING. Three
places, all of them the same shape: their template parameter is
constrained by nothing and satisfied structurally, and Mojo's traits are
nominal.

--- 129a. `ObjectiveLike` -- CLOSED ---------------------------------
`buildHistogramsKernel`, `findBestSplitsKernel` and `leafKernel` are
templated on `typename ObjectiveT` with no constraint; Mojo traits are
nominal, so that list has to be written down somewhere.

It is written down in `objectives.mojo` as `trait ObjectiveLike`, and
every launcher here is generic on `O: ObjectiveLike`. The merge-time
item this block used to describe -- two forwarding adapter structs and
six overloaded launchers, pending someone moving the trait -- HAPPENED.
The adapters and the overloads are gone; there is nothing left to
delete. The paragraph describing them is deleted rather than annotated,
because it described code that is not in this file.

--- 129b. `ScanBin`, SO `pdf_to_cdf` CAN SEE A BIN ------------------
`core/block_scan.pdf_to_cdf` -- which IS `:259-283`, already implemented, and
is used rather than rewritten -- is generic over `BlockScanElement`
(`zero()`, `plus()`). `bins.mojo`'s `Bin` declares `__init__` and
`__add__` and does not declare that trait. `ScanBin[B]` is a
single-field wrapper that does, and the histogram pointer is
`unsafe_bitcast` to it at the one call site. A one-field struct has the
layout of its field, and the check reads the cdf back THROUGH THE BIN
TYPE per cell, so a layout surprise is visible rather than assumed away.
PRICE: one adapter struct. MERGE-TIME item, same as 129a.

--- 129c. `lower_bound` IS DUPLICATED TO CARRY AN ADDRESS SPACE -----
`builder_kernels.mojo`'s `lower_bound` -- their `:118-133`, already implemented
-- takes `MutPointer[Scalar[dtype], ao]`, whose address space defaults to
GENERIC. The histogram kernel's shared arm calls it on a THREADGROUP
pointer (`:340`, after `quantiles_for_split = shared_quantiles` at
`:329`), and Metal has no generic address space to cast that into. The
function is duplicated below with an `address_space` parameter added and
NOTHING else changed -- same `end = len - 1`, same clamp, same loop.
PRICE: two copies of a nine-line search that must not drift. MERGE-TIME
item: adding the parameter to the original deletes this copy, and that is
a one-line change to a file this lane does not own.

NOT A DEVIATION, recorded because the brief asked and the answer is
"none": THERE IS NO `double` IN `builder_kernels_impl.cuh`. `grep -n
double` over their whole file returns nothing. Every wide type in it is
`std::int64_t` (`NodeSplitPartitionState::left_count` at `:37`,
`cub::BlockReduce<std::int64_t>` at `:59`, `thread_count` at `:70`,
`global_sample_count` at `:373`) or `std::size_t` (`:50`, `:71`, `:101`,
`:110-113`, `:164`). The float64 that the RF learner does carry is in
`bins.cuh` (DEVIATION 101b, fixed-point), `dataset.h` (DEVIATION 100,
`sample_weight` at Float32) and `builder_kernels.cuh`'s
`packHistograms` (DEVIATION 122, declined with the multi-GPU path). Per
site in THIS file: `left_count` stays Int64 in `NodeSplitPartitionState`,
`global_sample_count` stays Int64, and the only narrowing is DEVIATION
127's block reduction, priced there.

NOT A DEVIATION, A HOST-SIDE HAZARD THE CALLER MUST KNOW ABOUT, and the
most important paragraph in this block for whoever writes `builder.mojo`.
**MOJO DESTROYS A VALUE AT ITS LAST USE, NOT AT THE END OF SCOPE, AND
EVERY LAUNCHER BELOW TAKES RAW `MutPointer`s.** So

    var q_nbins = ctx.enqueue_create_buffer[DType.int32](n_cols)
    var quantiles = Quantiles[dtype](q_arr.unsafe_ptr(), q_nbins.unsafe_ptr())
    ...
    launch_find_best_splits_kernel(ctx, ..., quantiles, ...)

frees `q_nbins` at the `.unsafe_ptr()` line -- its last use -- and the NEXT
`enqueue_create_buffer` is handed the same address. MEASURED, not
theorised: `builder_kernels_check.mojo`'s arm C read `n_bins` as
-8388609, which is the bit pattern of `Split::Min()`, because `q_nbins`
had been freed and the `splits` buffer allocated on top of it. The arm had
gone GREEN once before that, so this is a RACE and a green run is not
evidence it is absent.

THE RULE FOR EVERY CALLER OF THESE FOUR LAUNCHERS: any `DeviceBuffer`
whose contents a kernel will read must have a use AFTER the
`ctx.synchronize()` that waits on the launch. `_ = buf^` on the line after
the synchronize is enough and is what the check does. The same applies to
the `HostBuffer` behind an `enqueue_copy` -- `enqueue_copy` is
asynchronous, so a host staging buffer freed at `.unsafe_ptr()` is read
after free. `builder.mojo` holds these buffers as struct FIELDS, which is
immune by construction; anything holding one as a local is not.

NOT A DEVIATION, A MEASURED PLATFORM TRAP, recorded because it cost this
lane an hour and it will cost the next one the same. **BINDING AN
`ImplicitlyCopyable` STRUCT LOADED FROM A DEVICE POINTER TO A LOCAL `var`
CRASHES THE METAL COMPILER.** Not a Mojo error -- a clean compile followed
by `error: Metal Compiler failed to compile metallib. Please submit a bug
report.` with no line number and no symbol. Bisected to a nine-line
reproducer this session:

    @fieldwise_init
    struct NWI(ImplicitlyCopyable, Movable):
        var idx: Int
        var depth: Int32
        var instances: IR          # IR is two Ints

    def k(p: MutPointer[NWI, MutAnyOrigin], o: ...):
        var wi = p[unsafe_offset=0]        # <- CRASHES metallib
        o[unsafe_offset=0] = Int32(wi.instances.count)

The three spellings that DO compile and run, measured one at a time:

    ref wi = p[unsafe_offset=0]                       # OK
    o[...] = Int32(p[unsafe_offset=0].instances.count)  # OK, inline
    var x = p[unsafe_offset=0].copy()                 # OK *only* when the
                                                     # struct is `Copyable,
                                                     # Movable` and NOT
                                                     # `ImplicitlyCopyable`

`.copy()` on an `ImplicitlyCopyable` struct crashes exactly as the implicit
form does, so "add `.copy()`" is NOT the fix and a reader who tries it will
conclude the trap is elsewhere. THE FIX IS `ref`. Every read of
`NodeWorkItem`, `WorkloadInfo`, `InstanceRange` and `SparseTreeNode` in
this file is therefore a `ref` binding, which is also what their
`const auto work_item = work_items[nid];` costs on their compiler -- a
copy of a POD that the optimiser folds into the loads it already needed.
`DatasetView`, `Quantiles`, the objectives and the `*Args` blobs are
`Copyable, Movable`, so those keep `.copy()`.

NOT A DEVIATION EITHER, recorded because the number looks like a choice:
`raft::WarpSize` at `:365` is a hardcoded 32 and `n_split_warps` is
`ceildiv(TPB, WarpSize)`. This implementation uses Mojo's queried `WARP_SIZE`, per
this repository's standing rule and per DEVIATION 104 in `split.mojo`,
which already priced the width for the reduction this scratch feeds.
=================================================================
"""

from core.soft_f64 import sf64_from_f32
from max.gpu import (
    WARP_SIZE,
    block_dim,
    block_idx,
    grid_dim,
    lane_id,
    thread_idx,
)
from core.accelerator_target import TARGET_HAS_AMD_GPU, TARGET_HAS_APPLE_GPU, TARGET_HAS_NVIDIA_GPU
# lane fast-trees (2026-12-02): `fast` NVIDIA/AMD defaults (fast-only file; False in identical)
from ensemble.decisiontree.batched_levelalgo.fast_pass_switches import (
    FAST_RF_HIST_SIMD_AGG,
    FAST_RF_HIST_COLUMNS4_AMD,
    FAST_RF_FBS_WARP,
)
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys.compile import is_defined
from std.sys.info import size_of
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from ensemble.block_reduce import block_flush_count_i32, block_reduce_sum
from ensemble.leaf_moment_body import leaf_moment_add  # lane w702: a multi-output leaf's moments
from core.launch_log import log_launch
from ensemble.launch_clock import log_launch_ctx
from ensemble.block_scan import BlockScanElement, pdf_to_cdf
from ensemble.scan_by_key import (
    ScanByKeyElement,
    ScanByKeyOps,
    launch_inclusive_scan_by_key,
    scan_by_key_block_agg_bytes,
    scan_by_key_temp_bytes,
)

from ensemble.decisiontree.batched_levelalgo.bins import (
    Bin,
    BinScales,
    RegressionBinLike,
    _quantize,
)
from std.atomic import Atomic, Ordering
from max.gpu.primitives.warp import shuffle_idx as _hist_shuffle_idx
from max.gpu.primitives.warp import sum as _hist_warp_sum
from ensemble.decisiontree.batched_levelalgo.dataset import DatasetView
from ensemble.decisiontree.batched_levelalgo.objectives import (
    ObjectiveLike,
    ClassificationObjectiveFunction,
    RegressionObjectiveFunction,
)
from ensemble.decisiontree.batched_levelalgo.quantiles import Quantiles
from ensemble.decisiontree.batched_levelalgo.split import (
    PINNED_SPLIT_REDUCE_LANES,
    Split,
)
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
    NUMERIC_IDENTICAL,
)
from ensemble.decisiontree.batched_levelalgo.kernels.builder_kernels import (
    InstanceRange,
    NodeWorkItem,
    SharedMemoryConfig,
    WorkloadInfo,
    recombine_seed_halves,
    sampled_column_at,
    sampled_columns_for_node,
)
from ensemble.flatnode import SparseTreeNode
# lane w652: the constrained builder's kernels (`find_best_splits_mono_kernel` and after) only
from checks.numerics import ftz
from ensemble.monotonic_cst import mono_clip


# `builder_kernels_impl.cuh:34` -- `static constexpr int TPB_DEFAULT = 128;`
# (and `builder.cuh:161`, the same constant declared twice in their tree).
comptime TPB_DEFAULT = 128

# DEVIATION 404 -- the one line the gbdt kernel files also carry
# (`comptime BUILD_MODE = GLOBAL_NUMERIC_MODE`): the numeric mode is read
# from `checks/numerics` ONCE here, and the split reduction's width pin
# defaults from it. Checks may instantiate either arm explicitly through
# `find_best_splits_kernel`'s `pinned_reduce` parameter without flipping
# the global.
from checks.numerics import GLOBAL_NUMERIC_MODE as BUILD_MODE

comptime SPLIT_REDUCE_PINNED_DEFAULT = BUILD_MODE == NUMERIC_IDENTICAL

# TOMBSTONE: MOJOLEARN_IDN_RF_SAMPLE_PER_NODE_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_RF_SAMPLE_PER_NODE_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path switch; EXP:2438 DELETED) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-38-trees.patch; record in docs/TOMBSTONES.md.
comptime IDN_RF_SAMPLE_PER_NODE = BUILD_MODE == NUMERIC_IDENTICAL
"""fam-forests (2026-10-04), IDENTICAL on every vendor: the per-node feature
sampler below (`SAMPLE_PER_NODE_DEFAULT`). `sampled_columns_for_node` writes
the same integers as `k` calls of `sampled_column_at` (one Feistel bijection
per node instead of one per (node, column)), so no bit of a forest moves and
the host column needs no change."""

# TOMBSTONE: MOJOLEARN_RF_FAST_SAMPLE_PER_COLUMN (old per-column arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_RF_FAST_SAMPLE_PER_COLUMN.patch; record in docs/TOMBSTONES.md.
comptime SAMPLE_PER_NODE_DEFAULT = (
    BUILD_MODE == NUMERIC_FAST
) or IDN_RF_SAMPLE_PER_NODE
"""FAST only: the fused setup's feature sampler runs one thread per node
(`sampled_columns_for_node`) instead of one per (node, column), drawing
each node's 24-key bijection once instead of `k` times. Same columns."""

# TOMBSTONE: MOJOLEARN_RF_SPLIT_CANDIDATES (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_RF_SPLIT_CANDIDATES.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_RF_SPLIT_CANDIDATES_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_RF_SPLIT_CANDIDATES_OFF.patch; record in docs/TOMBSTONES.md.
comptime HIST_SPLIT_CANDIDATES_DEFAULT = BUILD_MODE == NUMERIC_IDENTICAL or (
    BUILD_MODE == NUMERIC_FAST
    and (
        TARGET_HAS_APPLE_GPU
        # lane fast-trees: the warp split kernel's candidate slots (the Apple FAST pair)
        or FAST_RF_FBS_WARP
    )
)
"""IDENTICAL, EVERY VENDOR (DEVIATION 5611, 2026-09-27): the node's split
is merged from per-block candidate slots by `merge_split_candidates_kernel`
after the split kernel returns, never through the node's device mutex. The
mutex merge reads and writes the node's `Split` with PLAIN loads and stores
inside the critical section, which is correct only where a plain load after
the acquire sees another threadgroup's plain store. The M3 GPU (m3ultra,
m3ultra-b) broke that: 17 trees lanes DISAGREE there, `denormal` and
`denormal_ftz` (the same flushed X) gave DIFFERENT forests on one Mac, while
M2, M4, CUDA, HIP and CPU agree and a one-column-per-node forest
(RandomTreesEmbedding) agrees on M3. A lost candidate is a wrong tree. The
candidate fold uses `update`, the same total order over (gain, colid) with
distinct columns per block, so the bits equal a correct mutex merge's on
every other column.

FAST: each `find_best_splits` block stores its winner in its own
candidate slot and `merge_split_candidates_kernel` folds a node's slots
with `Split.update` (a total order), instead of every block spinning on
the node's device mutex. Same winner. Off-Apple FAST NOT FLIPPED
(the opt-in was deleted 2026-11-15): Apple M4 1M rows, hashes
unchanged, taxireg 0.993, taxi 1.018 -- the mutex is not the cost here.
ON BY DEFAULT on Apple since the SIMD-group split kernel
(`FBS_WARP_DEFAULT`): with 40 columns per pass every node's mutex took
up to 40 publishes; 5 trees 1M x 220 regression split time 5.1 -> 3.6 s,
same forest.
`MOJOLEARN_RF_EXP_NO_SPLIT_MUTEX` is the racy pricing arm (never a
build default; its forests move run to run and its build gate refuses).
"""

# TOMBSTONE: MOJOLEARN_RF_SMALL_NODE_FUSED (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_RF_SMALL_NODE_FUSED.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: SMALL_NODE_FUSED_DEFAULT (= the folded T05) removed with its builder branch.)

# TOMBSTONE: MOJOLEARN_RF_SMALL_NODE_1024 (DROPPED-noise) deleted 2026-10-03 by baa477878; code recoverable at baa477878^.
# Restore: git apply experiments/removed/MOJOLEARN_RF_SMALL_NODE_1024.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_RF_SMALL_NODE_256 (inert: its SMALL_NODE_ROWS was read by nothing) deleted 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_RF_SMALL_NODE_256.purge-trees.patch

comptime IDN_RF_HIST_ZERO = (
    BUILD_MODE == NUMERIC_IDENTICAL
    and not TARGET_HAS_APPLE_GPU
)
"""fam-forests (2026-10-04), IDENTICAL on NVIDIA and AMD: zero-after-read
(`HIST_ZERO_AFTER_READ_DEFAULT`, below), which Apple IDENTICAL already takes.
One `hist_zero` launch fewer per column pass of every sampling round; zeros
are zeros, so no bit moves."""
# TOMBSTONE: MOJOLEARN_IDN_RF_HIST_ZERO_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_RF_HIST_ZERO_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path switch; EXP:2438 DELETED) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-38-trees.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_RF_FAST_HIST_ZERO_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_RF_FAST_HIST_ZERO_OFF.patch; record in docs/TOMBSTONES.md.

comptime HIST_ZERO_AFTER_READ_DEFAULT = (
    BUILD_MODE == NUMERIC_FAST
    or (BUILD_MODE == NUMERIC_IDENTICAL and TARGET_HAS_APPLE_GPU)
    or IDN_RF_HIST_ZERO
)
"""FAST, and Apple IDENTICAL since trees-apple2 (2026-09-28; zeros are
zeros, so no bit of a forest can move; see the ordering note at the zero
in `find_best_splits_kernel`): `find_best_splits_kernel` re-zeroes the histogram cells it
consumed, so the builder zeroes the histogram workspace ONCE and every later
sampling round skips its `hist_zero` launch. On Metal each launch is its own
command buffer (about 0.2 ms of GPU timeline at 1M rows on the M4), and the
per-round zero was one launch in five. The histogram kernel writes exactly the
`n_bins * n_classes` cells each (node, column) block of this kernel reads, so
the workspace is all-zero again when the kernel retires. Same zeros, same
model."""

# `builder.cuh:163`. Their comment: "Tunable performance heuristic for the
# shared-memory histogram path. Large per-block histograms, usually from
# large n_classes, can reduce occupancy enough that global memory is faster
# even when the histogram fits in shared memory. 16 KiB keeps small/default
# histograms in shared memory while avoiding the large-class shared-memory
# slowdown measured locally."
comptime TUNABLE_SPLIT_HISTOGRAM_DYNAMIC_SMEM_LIMIT_BYTES = 16 * 1024

# TOMBSTONE: MOJOLEARN_IDN_RF_STREAM_REPLICAS (DROPPED) deleted 2026-10-07 by e5ad4d891; code recoverable at e5ad4d891^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_RF_STREAM_REPLICAS.patch; record in docs/TOMBSTONES.md.
# ================= DEVIATION BLOCK 2012 =================
# PRIVATIZED SHARED SUB-HISTOGRAMS -- NOT theirs (2026-09-01). OFF BY
# DEFAULT (1 compiles cuML's single shared histogram byte-for-byte).
#
# WHAT UPSTREAM DOES. cuML's shared arm keeps ONE histogram per block
# (`builder_kernels_impl.cuh:322-333`); all TPB threads contend on the
# same shared cells with atomics. Both GPU competitors split that copy
# to cut intra-SIMD-group atomic serialization: CatBoost replicates each
# warp's histogram into `8 >> InnerHistBits` sub-warp copies
# (`hist_one_byte.cu:56-61`, `innerHistStart` from the low lane bits)
# and rotates the write pattern per lane; LightGBM's OpenCL learner
# keeps `NUM_BANKS = 8` replicated sub-histograms per workgroup
# (`ocl/histogram16.cl:26-32`, bank from the lane bits) for the same
# reason. cuML has neither (verified at the pin).
#
# WHY IT MATTERS HERE. When the rows of one SIMD group land in the same
# (bin, class) cell -- a skewed class, a dominant bin -- their shared
# atomics serialize the whole group. With P copies indexed by
# CONSECUTIVE LANE GROUPS (CatBoost's assignment: lanes [0, W/P) ->
# copy 0, etc.), a fully-conflicting group serializes at depth W/P per
# copy instead of W. DEVIATION 2011 raises per-block row counts by R,
# which raises exactly this contention -- the two candidates compound.
#
# WHAT THIS DEVIATION DOES. `SMEM_COPIES = P > 1` (binned shared arm
# ONLY -- the searching arm carves its quantiles at `histogram_len` and
# is left byte-identical): the blob holds P copies of the live
# `histogram_len` cells when they fit (`p_live = P` if
# `histogram_len * P <= SMEM_BIN_SLOTS`, else 1 -- runtime, uniform
# across the block since `histogram_len` is), each thread accumulates
# into copy `(lane % WARP_SIZE) // (WARP_SIZE // p_live)`, and the
# flush sums the copies per cell before its ONE global AtomicAdd -- so
# global traffic is UNCHANGED and only the shared-memory contention
# shape moves. Zero-init covers `p_live * histogram_len`.
#
# BIT-IDENTITY ARGUMENT. Every cell's value is an integer (or
# fixed-point Int32) sum over the same increment multiset; splitting
# the sum into P partial sums and adding them in the flush is the same
# integer arithmetic in a different association -- exact, per the same
# argument DEVIATION 101/2001/2011 rest on. `WARP_SIZE % P == 0` is a
# comptime assert (P = 4 divides 32 and 64: GPU-agnostic, no vendor
# branch).
#
# PRICE. P x the shared footprint of the LIVE cells (2 KiB -> 8 KiB at
# 4 classes x 128 bins x UInt32; the 16 KiB blob is RESERVED either way
# under DEVIATION 103a, so occupancy does not move), P-1 extra shared
# reads per cell at flush, and a fallback to P = 1 exactly when the
# copies do not fit (the check pins both arms of that dispatch).
#
# `sabotage == 4` is a CHECK HOOK, live only in the P > 1 flush: it
# sums copy 0 alone, so every cell fed by lanes of copies 1..P-1
# UNDERCOUNTS (moved cells must satisfy got <= want, never got > want)
# -- the reach proof, since the forest cannot move under the flag by
# construction. 0 is the only value a shipping caller may pass.
#
# UNVERIFIED, RUN OWED (archive/plans/ensemble/PLAN.md "2026-09-01
# candidate round"). The candidate arm is P = 4.
# =========================================================
# P = 1 is shipped; checks pin P > 1 explicitly.
# N07 / TREES_T01 streamed exact histogram replicas: DELETED 2026-10-07
# (lane trees-cleanup). Lost on both vendors at source cbcc8dcd3303:
# 100000x32 AMD 1.034, NVIDIA L40S 1.293; NVIDIA 131071x17 1.227.
# Row in docs/apple-fast/EXPERIMENTS.md; recoverable at 8be4d20d4.
# TOMBSTONE: MOJOLEARN_2012_SMEM_COPIES4 (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_2012_SMEM_COPIES4.patch; record in docs/TOMBSTONES.md.
comptime HIST_SMEM_COPIES_DEFAULT = 1


def default_smem_bin_slots[B: Bin]() -> Int:
    """DEVIATION 103a's default blob size, in whole `BinT` slots."""
    return TUNABLE_SPLIT_HISTOGRAM_DYNAMIC_SMEM_LIMIT_BYTES // size_of[B]()


# DEVIATION 1894 -- the leaf kernel's shared histogram is sized to its
# NEED, not to 103a's 16 KiB blob. Their `smem_size = sizeof(BinT) *
# dataset.num_outputs` (`builder.cuh:654`) is 4-12 bytes for regression
# and `4 * n_classes` for classification; the old default reserved
# `default_smem_bin_slots` (16 KiB) whatever the need. 1024 outputs is a
# comptime bound, not a heuristic: `launch_leaf_kernel` still checks the
# caller's `smem_size` against the instantiation and RAISES past it, so
# a >1024-class forest fails by name at launch (as it previously did
# past 16 KiB / size_of[BinT] classes) instead of corrupting a leaf; the
# fix there is a larger explicit `LEAF_SMEM_BIN_SLOTS` instantiation.
comptime LEAF_SMEM_MAX_OUTPUTS = 1024


# ===========================================================================
# DEVIATION 129c -- `lower_bound` with an address space.
# ===========================================================================


@always_inline
def lower_bound_aspace[
    dtype: DType, ao: MutOrigin, aspace: AddressSpace, //
](
    array: MutPointer[Scalar[dtype], ao, address_space=aspace],
    len: Int32,
    element: Scalar[dtype],
) -> Int32:
    """`builder_kernels.cuh:118-133`, duplicated per DEVIATION 129c.

    "Returns the lowest index in `array` whose value is greater or equal
    to `element`. Values outside the quantile range are clamped to the
    edge bins: values below the first quantile return 0, and values above
    the last quantile return len - 1." (their `:115-117`)

    `end` starts at `len - 1`, NOT `len`. That one character is the upper
    clamp and is why this is not `std::lower_bound`.
    """
    var start = Int32(0)
    var end = len - Int32(1)
    while start < end:
        var mid = (start + end) // Int32(2)
        if array[unsafe_offset = Int(mid)] < element:
            start = mid + Int32(1)
        else:
            end = mid
    return start


# ===========================================================================
# DEVIATION 129a -- the objective trait their `typename ObjectiveT` implies.
# ===========================================================================


@fieldwise_init
struct ScanBin[B: Bin](BlockScanElement):
    """One `BinT`, wearing `core/block_scan`'s trait.

    A single-field struct has the layout of its field, so a
    `MutPointer[BinT]` bitcast to a `MutPointer[ScanBin[BinT]]` addresses
    the same bins. `pdf_to_cdf` is `:259-283` and is used, not rewritten.
    """

    var b: Self.B

    @staticmethod
    @always_inline
    def zero() -> Self:
        """Their `BinT()`, e.g. `bins.cuh:22`."""
        return Self(Self.B())

    @always_inline
    def plus(self, rhs: Self) -> Self:
        """Their `operator+`, e.g. `bins.cuh:48-52`. Operand order is
        theirs: `a.plus(b)` is `a + b`."""
        return Self(self.b + rhs.b)


# ===========================================================================
# DEVIATION 128a -- one-element device buffers for the by-value arguments.
# ===========================================================================


#: lane idn-regress: staging slots per by-value argument buffer. A changed
#: upload writes the next slot and the queue is drained once per ARGS_RING
#: changed uploads (box-run-2's async-source fix drained on every one).
comptime ARGS_RING = 16


struct DeviceArgs[F: Copyable & Deinitable](Movable):
    """`core/scan_by_key.upload_device_functor`'s mechanism, widened from
    `TrivialRegisterPassable` to `Copyable & Movable`.

    Owned by the CALLER and reused every level: a kernel inside a tree
    builder must not allocate. `host` must come from
    `enqueue_create_host_buffer`, because `enqueue_copy` is host<->device
    only and a device pointer handed in as `src_ptr` is a silent no-op on
    this target.
    """

    var host: HostBuffer[DType.uint8]
    # DEVIATION 1917 -- the candidate's staging. `upload` writes the new
    # value HERE first and byte-compares it against `host` (the bytes the
    # last enqueued copy sent); identical bytes skip the device copy
    # entirely, because the in-order queue already delivered them. Both
    # pinned buffers are zero-filled once at construction so the padding
    # bytes a fieldwise store never touches are STABLE ZEROS on both
    # sides -- a spurious padding mismatch can only cost an extra copy
    # (fail-safe), never skip a real change.
    var cmp: HostBuffer[DType.uint8]
    var staged: Bool
    var dev: DeviceBuffer[DType.uint8]
    # lane idn-regress: `host` is a ring of ARGS_RING staging slots; `cur`
    # holds the last-sent bytes, `used` counts the slots written since the
    # last drain (see `upload`).
    var cur: Int
    var used: Int

    def __init__(out self, ctx: DeviceContext) raises:
        var nbytes = size_of[Self.F]()
        self.host = ctx.enqueue_create_host_buffer[DType.uint8](nbytes * ARGS_RING)
        self.cmp = ctx.enqueue_create_host_buffer[DType.uint8](nbytes)
        self.staged = False
        self.dev = ctx.enqueue_create_buffer[DType.uint8](nbytes)
        self.cur = 0
        self.used = 0
        # Pinned host memory arrives with arbitrary contents; the compare
        # below must never read an uninitialized byte. Host-side stores;
        # nothing on the device reads either buffer.
        var hp = self.host.unsafe_ptr()
        var cp = self.cmp.unsafe_ptr()
        for i in range(nbytes * ARGS_RING):  # small-loop(nbytes * ARGS_RING: launch-argument bytes): zero-fills the staging ring once
            hp.unsafe_store(i, UInt8(0))
        for i in range(nbytes):
            cp.unsafe_store(i, UInt8(0))

    def upload(
        mut self, ctx: DeviceContext, args: Self.F
    ) raises -> MutPointer[Self.F, MutUntrackedOrigin]:
        """DEVIATION 1917: the copy is enqueued ONLY when the bytes moved.
        If the candidate's bytes equal the last-sent bytes, the device
        already holds this value (the queue is in-order and every kernel
        reading the pointer is enqueued after the copy that staged it),
        so re-sending is pure transfer waste. In `fit_forest` this turns
        the per-tree restaging that `_invalidate_args_cache` forces into
        a per-fit cost: each pipeline slot's dataset bytes (pointers,
        counts, strides) are identical for every tree it builds, so tree
        2..N's uploads compare equal and enqueue nothing. A caller whose
        bytes DID change pays exactly the pre-1917 path."""
        var nbytes = size_of[Self.F]()
        self.cmp.unsafe_ptr().unsafe_bitcast[Self.F]()[
            unsafe_offset=0
        ] = args.copy()
        var hp = self.host.unsafe_ptr().unsafe_offset(self.cur * nbytes)
        var cp = self.cmp.unsafe_ptr()
        if self.staged:
            var same = True
            for i in range(nbytes):  # small-loop(nbytes: launch-argument bytes): compares one staged args struct
                if hp.unsafe_load(i) != cp.unsafe_load(i):
                    same = False
                    break
            if same:
                return self.device_ptr()
        # box-run-2 (2026-10-05): `host` is the SOURCE of the previous
        # enqueued copy. A pinned host->device copy is asynchronous (HIP and
        # CUDA read the host bytes when the queue reaches the copy), so
        # overwriting `host` while that copy is still queued sends the NEW
        # bytes to every kernel enqueued before it. The device level loop
        # enqueues several batches without a host wait, which turned this into
        # a GPU memory access fault on the MI325X (DART gate, async only;
        # gone under AMD_SERIALIZE_KERNEL=3 / RF_LAUNCH_CLOCK=1). Drain the
        # queue before reusing the staging bytes; unchanged uploads (the
        # common case, DEVIATION 1917) still skip both the copy and the wait.
        # lane idn-regress: the drain box-run-2 added here (every changed
        # upload waited for the whole queue; the device level loop changes
        # its args every batch) is now one drain per ARGS_RING changed
        # uploads: each upload stages into the NEXT ring slot, so no queued
        # copy's source is overwritten, and a slot is reused only after the
        # drain that retires every copy reading it.
        var nxt = (self.cur + 1) % ARGS_RING if self.staged else 0
        if self.used >= ARGS_RING:
            ctx.synchronize()
            self.used = 0
        var np_ = self.host.unsafe_ptr().unsafe_offset(nxt * nbytes)
        for i in range(nbytes):
            np_.unsafe_store(i, cp.unsafe_load(i))
        log_launch_ctx(ctx, "xfer_args_upload")
        ctx.enqueue_copy(dst_buf=self.dev, src_ptr=np_)
        self.cur = nxt
        self.used += 1
        self.staged = True
        return self.device_ptr()

    def device_ptr(mut self) -> MutPointer[Self.F, MutUntrackedOrigin]:
        """The device-side pointer of the LAST `upload`. DEVIATION 1893:
        the launchers take this instead of re-uploading, so a caller
        whose args have not changed since its last `upload` re-hands the
        same bytes without a copy. Valid only after at least one
        `upload`; the contents are whatever that upload staged."""
        return (
            self.dev.unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[Self.F]()
        )


# ===========================================================================
# DEVIATION 1916 -- ONE setup launch per sampling round.
# ===========================================================================

# The fused kernel's block width. 256 was `sample_features`'s width; the
# other two writes ran at 128 (initSplit) and as a memset. Every write
# below is a pure function of its flat index, so the width moves no value.
comptime PHASE_SETUP_TPB = 256
# TOMBSTONE: MOJOLEARN_RF_NODESPLIT_ZERO_AFTER_READ (DROPPED-noise) deleted 2026-10-03 by 931143bf8; code recoverable at 931143bf8^.
# Restore: git apply experiments/removed/MOJOLEARN_RF_NODESPLIT_ZERO_AFTER_READ.patch; record in docs/TOMBSTONES.md.

def phase_setup_kernel[
    dtype: DType
](
    splits: MutPointer[Split[dtype], MutAnyOrigin],
    n_splits: Int32,
    mutex: MutPointer[Int32, MutAnyOrigin],
    n_mutex: Int32,
    column_samples: MutPointer[Int32, MutAnyOrigin],
    work_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    n_column_samples: Int32,
    treeid: Int32,
    seed_lo: Int32,
    seed_hi: Int32,
    sample_offset: Int32,
    n_cols: Int32,
    k: Int32,
):
    """DEVIATION 1916: `computeBestSplits`'s three independent setup writes
    -- `initSplit` (`builder.cuh:489` / `split.cuh:284-289`), the mutex
    re-zero (`:490`) and `sampleFeatures` (`:505-520`) -- as ONE launch.

    cuML enqueues them as three cheap CUDA ops on the stream; here every
    enqueue is host-priced, and a covtype fit pays the trio ~9.5k times
    (once per sampling round). Fusing is pure orchestration: the three
    write DISJOINT buffers (`splits`, `mutex`, `column_samples`), none
    reads what another writes, and every element is a pure function of
    its flat index and the arguments -- `splits[i] = Split()` (their
    default-construct lambda), `mutex[i] = 0` (their memset, over the
    full `max_batch_size` extent), and `column_samples[i] =
    sampled_column_at(...)` (the SAME `@always_inline` body
    `sample_features_kernel` runs, imported, not restated). No
    accumulation exists in any of the three, so no accumulation order can
    move; the thread/block shape is free to differ from the originals'.

    ORDER AGAINST THE PHASE UPLOAD: the feature sample reads
    `work_items[...]` from the device arena, so this launch must be
    enqueued AFTER `_enqueue_phase_upload` -- which also covers the two
    writes that used to be enqueued before it (nothing between their old
    position and the first reader, `find_best_splits`, reads `splits` or
    `mutex`; the in-order queue makes the two positions equivalent to
    every reader).
    """
    var seed = recombine_seed_halves(seed_lo, seed_hi)
    var extent = Int(n_splits)
    if Int(n_mutex) > extent:
        extent = Int(n_mutex)
    if Int(n_column_samples) > extent:
        extent = Int(n_column_samples)
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    comptime if SAMPLE_PER_NODE_DEFAULT:
        # FAST: one thread per NODE draws its bijection once and writes its
        # `k` columns (`sampled_columns_for_node`); same integers as the
        # per-sample arm below, `k` times fewer key streams.
        var n_nodes = Int(n_column_samples) // Int(k)
        while idx < extent:
            if idx < Int(n_splits):
                splits[unsafe_offset=idx] = Split[dtype]()
            if idx < Int(n_mutex):
                mutex[unsafe_offset=idx] = Int32(0)
            if idx < n_nodes:
                sampled_columns_for_node(
                    work_items, idx, seed, treeid, sample_offset, n_cols, k,
                    column_samples.unsafe_offset(idx * Int(k)),
                )
            idx += stride
        return
    while idx < extent:
        if idx < Int(n_splits):
            # `split.cuh:284-289` -- a default-constructed Split.
            splits[unsafe_offset=idx] = Split[dtype]()
        if idx < Int(n_mutex):
            # `builder.cuh:490` -- zeroed over max_batch_size entries,
            # not just the live ones.
            mutex[unsafe_offset=idx] = Int32(0)
        if idx < Int(n_column_samples):
            column_samples[unsafe_offset=idx] = sampled_column_at(
                work_items, idx, seed, treeid, sample_offset, n_cols, k
            )
        idx += stride


def launch_phase_setup_kernel[
    dtype: DType
](
    ctx: DeviceContext,
    splits: MutPointer[Split[dtype], MutUntrackedOrigin],
    n_work_items: Int,
    mutex: MutPointer[Int32, MutUntrackedOrigin],
    n_mutex: Int,
    column_samples: MutPointer[Int32, MutUntrackedOrigin],
    work_items: MutPointer[NodeWorkItem, MutUntrackedOrigin],
    n_column_samples: Int,
    treeid: Int32,
    seed: UInt64,
    sample_offset: Int,
    n_cols: Int,
    n_sampled_cols: Int,
) raises:
    """DEVIATION 1916's launcher. The seed splits into two Int32 halves BY
    BIT PATTERN with every intermediate bound to a `var` -- the same
    load-bearing spelling `Builder._sample_features` carried (chaining
    the conversions folds to one sign-extending cast); the kernel
    recombines through `recombine_seed_halves`, the single-sourced
    masks."""
    var extent = n_work_items
    if n_mutex > extent:
        extent = n_mutex
    if n_column_samples > extent:
        extent = n_column_samples
    if extent == 0:
        return
    var hi_u = (seed >> 32).cast[DType.uint32]()
    var lo_u = (seed & 0xFFFFFFFF).cast[DType.uint32]()
    var hi_arg = hi_u.cast[DType.int32]()
    var lo_arg = lo_u.cast[DType.int32]()
    log_launch_ctx(ctx, "phase_setup")
    ctx.enqueue_function[phase_setup_kernel[dtype]](
        splits.unsafe_origin_cast[MutAnyOrigin](),
        Int32(n_work_items),
        mutex.unsafe_origin_cast[MutAnyOrigin](),
        Int32(n_mutex),
        column_samples.unsafe_origin_cast[MutAnyOrigin](),
        work_items.unsafe_origin_cast[MutAnyOrigin](),
        Int32(n_column_samples),
        treeid,
        lo_arg,
        hi_arg,
        Int32(sample_offset),
        Int32(n_cols),
        Int32(n_sampled_cols),
        grid_dim=ceildiv(extent, PHASE_SETUP_TPB),
        block_dim=PHASE_SETUP_TPB,
    )


# ===========================================================================
# THE NODE PARTITION -- `:36-46`, `:48-53`, `:55-82`, `:87-115`, `:117-142`,
# `:144-212`.
# ===========================================================================


@fieldwise_init
struct NodeSplitPartitionState(ScanByKeyElement):
    """`struct NodeSplitPartitionState`, `:36-38`."""

    # `:37` -- std::int64_t left_count;
    var left_count: Int64
    # `:38a` -- bool valid_row;
    var valid_row: Bool
    # `:38b` -- bool goes_left;
    var goes_left: Bool

    @staticmethod
    @always_inline
    def zero() -> Self:
        """`NodeSplitPartitionState{std::int64_t{0}, false, false}`, the
        value their own input functor returns for an invalid split
        (`:198`) and for an out-of-range row (`:201`)."""
        return Self(Int64(0), False, False)

    @always_inline
    def combine(self, rhs: Self) -> Self:
        """`NodeSplitPartitionScanOp::operator()`, `:42-44`:

            return {lhs.left_count + rhs.left_count, rhs.valid_row,
                    rhs.goes_left};

        `self` is `lhs`. THE FLAGS COME FROM THE RIGHT OPERAND -- copied,
        not paraphrased, because a reader who assumes a sum will get the
        flags wrong and the counts right, which is the failure a total
        check cannot see.
        """
        return Self(
            self.left_count + rhs.left_count, rhs.valid_row, rhs.goes_left
        )


def reset_local_left_counts_kernel[
    dtype: DType
](
    splits: MutPointer[Split[dtype], MutAnyOrigin],
    local_nleft: MutPointer[Int32, MutAnyOrigin],
    n_splits: Int32,
):
    """`resetLocalLeftCountsKernel`, `:48-53`.

        const auto idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx < n_splits) { splits[idx].local_nLeft = 0; }

    `local_nleft` is DEVIATION 127's shadow counter and is zeroed here so
    that the two live in lockstep from the same launch.
    """
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(n_splits):
        var s = splits[unsafe_offset=idx]
        s.local_nLeft = 0
        splits[unsafe_offset=idx] = s
        local_nleft[unsafe_offset=idx] = Int32(0)


def publish_local_left_counts_kernel[
    dtype: DType
](
    splits: MutPointer[Split[dtype], MutAnyOrigin],
    local_nleft: MutPointer[Int32, MutAnyOrigin],
    n_splits: Int32,
):
    """NOT IN THEIR SOURCE. DEVIATION 127's second half.

    Theirs accumulates straight into `splits[nid].local_nLeft` with a
    64-bit atomic; ours accumulates into a 32-bit shadow and widens it
    back here, before `NodeSplitPartitionWriter` reads the field at
    `:113` and before `builder.cuh:103` reads it on the host.
    """
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(n_splits):
        var s = splits[unsafe_offset=idx]
        s.local_nLeft = Int64(Int(local_nleft[unsafe_offset=idx]))
        splits[unsafe_offset=idx] = s


def finalize_pure_splits_kernel[
    dtype: DType
](
    splits: MutPointer[Split[dtype], MutAnyOrigin],
    n_splits: Int32,
):
    """NOT IN THEIR SOURCE. fam2-forests `IDN_RF_FUSED_PARTITION`.

    The device form of what `_read_splits_host` + `enqueue_node_split_replay` did on
    the host between the split search and the partition: a PURE node
    (DEVIATION 2502) is a leaf whatever candidate its slot holds, so its
    `colid` becomes -1 and every `split.IsValid()` guard of the partition
    kernels skips it. A slot that is not pure is left byte for byte as
    the split search published it, which is what the host re-upload
    carried for the fields the partition reads (`colid`, `quesval`).
    One thread per slot; no float work.
    """
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(n_splits):
        var s = splits[unsafe_offset=idx]
        if s.pure != Int32(0):
            s.colid = Int32(-1)
            splits[unsafe_offset=idx] = s


def launch_finalize_pure_splits_kernel[
    dtype: DType
](
    ctx: DeviceContext,
    splits: MutPointer[Split[dtype], MutUntrackedOrigin],
    n_work_items: Int,
) raises:
    """Launcher for `finalize_pure_splits_kernel`, the reset kernel's
    shape (`launch_node_split_kernel`'s first launch)."""
    if n_work_items == 0:
        return
    comptime FINALIZE_TPB = 128
    comptime k_fin = finalize_pure_splits_kernel[dtype]
    log_launch_ctx(ctx, "nodesplit_finalize_pure")
    ctx.enqueue_function[k_fin](
        splits.unsafe_origin_cast[MutAnyOrigin](),
        Int32(n_work_items),
        grid_dim=ceildiv(n_work_items, FINALIZE_TPB),
        block_dim=FINALIZE_TPB,
    )


@fieldwise_init
struct NodeSplitArgs[dtype: DType, label_dtype: DType](Copyable, Movable):
    """DEVIATION 128a's blob for `countLocalLeftKernel` (`:56`) and
    `nodeSplitCopyBackKernel` (`:122`), whose only by-value argument is
    the dataset."""

    var dataset: DatasetView[Self.dtype, Self.label_dtype]


def count_local_left_kernel[
    dtype: DType, label_dtype: DType, TPB: Int, sabotage: Int = 0
](
    argsp: MutPointer[NodeSplitArgs[dtype, label_dtype], MutAnyOrigin],
    work_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    splits: MutPointer[Split[dtype], MutAnyOrigin],
    workload_info: MutPointer[WorkloadInfo, MutAnyOrigin],
    local_nleft: MutPointer[Int32, MutAnyOrigin],
):
    """`countLocalLeftKernel`, `:55-82`.

    `sabotage` is a CHECK HOOK and 0 is the only value a caller may pass;
    1 drops their `split.IsValid()` guard (`:75`), so a node that found no
    split still counts rows and the partition writer -- which keeps the
    guard -- then places against a count that should have been zero.
    """
    # DEVIATION 1893: `ref`, not a whole-blob copy -- this kernel reads
    # `row_ids` once and `value()` once per thread, so the fields load
    # where they are used, as their by-value `dataset` costs after DCE.
    ref args = argsp[unsafe_offset=0]
    ref dataset = args.dataset

    # `:63-67`
    ref workload_info_cta = workload_info[unsafe_offset = Int(block_idx.x)]
    var nid = workload_info_cta.nodeid
    ref work_item = work_items[unsafe_offset = Int(nid)]
    var split = splits[unsafe_offset = Int(nid)]

    # `:69-78`. Their accumulator is `std::int64_t`; DEVIATION 127 prices
    # the Int32 here, and the summand is 0 or 1 with TPB of them.
    var thread_count = Int32(0)
    var range_pos = (
        Int(workload_info_cta.offset_blockid) * Int(block_dim.x)
        + Int(thread_idx.x)
    )
    comptime valid_guard = sabotage != 1
    var split_ok = split.IsValid()
    comptime if not valid_guard:
        # SABOTAGE: the `split.IsValid()` half of their `:75` guard goes.
        split_ok = True
    if split_ok and range_pos < work_item.instances.count:
        var row = dataset.row_ids[
            unsafe_offset = work_item.instances.begin + range_pos
        ]
        thread_count = Int32(1) if dataset.value(
            row, split.colid
        ) <= split.quesval else Int32(0)

    # `:79`
    var block_count = block_reduce_sum[DType.int32, TPB](thread_count)
    # `:80-82`, through `core/block_reduce`, which IS that flush.
    block_flush_count_i32(local_nleft, Int(nid), Int64(Int(block_count)))


struct NodeSplitPartitionOps[dtype: DType, TPB: Int, sabotage: Int = 0](
    ScanByKeyOps
):
    """Their three iterators, as one functor.

    `key` is `node_key` (`:190-192`), `load` is the `partition_state`
    lambda (`:193-...`) and `store` is
    `NodeSplitPartitionWriter::operator()` (`:97-114`) reached through
    `thrust::make_tabulate_output_iterator` (`:195-199`).

    THE FOUR DATASET FIELDS AND `value()` ARE DUPLICATED HERE, not held as
    a `DatasetView`; see DEVIATION 128b for why and for the price.

    `sabotage` is a CHECK HOOK and 0 is the only value a caller may pass.
    4 uses `left_count` where their `:110` uses `left_count - 1`, which
    shifts every left row one slot and leaves every count right. 5 drops
    the `state.valid_row` early return at `:99`.
    """

    comptime Elem = NodeSplitPartitionState

    # DEVIATION 128b -- `dataset.h:18`, `:28`, `:30`, `:36`.
    var data: MutPointer[Scalar[Self.dtype], MutUntrackedOrigin]
    var row_stride: Int64
    var col_stride: Int64
    var row_ids: MutPointer[Int32, MutUntrackedOrigin]
    # `:90-94` -- their writer's other four members.
    var work_items: MutPointer[NodeWorkItem, MutUntrackedOrigin]
    var splits: MutPointer[Split[Self.dtype], MutUntrackedOrigin]
    var workload_info: MutPointer[WorkloadInfo, MutUntrackedOrigin]
    var partition_row_ids: MutPointer[Int32, MutUntrackedOrigin]

    @always_inline
    def __init__[
        label_dtype: DType, //
    ](
        out self,
        dataset: DatasetView[Self.dtype, label_dtype],
        work_items: MutPointer[NodeWorkItem, MutUntrackedOrigin],
        splits: MutPointer[Split[Self.dtype], MutUntrackedOrigin],
        workload_info: MutPointer[WorkloadInfo, MutUntrackedOrigin],
        partition_row_ids: MutPointer[Int32, MutUntrackedOrigin],
    ):
        self.data = dataset.data
        self.row_stride = dataset.row_stride
        self.col_stride = dataset.col_stride
        self.row_ids = dataset.row_ids
        self.work_items = work_items
        self.splits = splits
        self.workload_info = workload_info
        self.partition_row_ids = partition_row_ids

    @always_inline
    def value(self, row: Int32, col: Int32) -> Scalar[Self.dtype]:
        """`dataset.h:40-44`, duplicated per DEVIATION 128b. The two
        int64 casts are theirs."""
        return self.data[
            unsafe_offset = Int(
                Int64(Int(row)) * self.row_stride
                + Int64(Int(col)) * self.col_stride
            )
        ]

    @always_inline
    def key(self, slot: Int) -> Int32:
        """`:190-192` -- `workload_info[slot / TPB].nodeid`."""
        return self.workload_info[unsafe_offset = slot // Self.TPB].nodeid

    @always_inline
    def load(self, slot: Int) -> Self.Elem:
        """The `partition_state` lambda, `:193-204`, branch for branch."""
        ref workload_info_cta = self.workload_info[
            unsafe_offset = slot // Self.TPB
        ]
        var nid = workload_info_cta.nodeid
        ref work_item = self.work_items[unsafe_offset = Int(nid)]
        var split = self.splits[unsafe_offset = Int(nid)]
        # `:198`
        if not split.IsValid():
            return Self.Elem(Int64(0), False, False)

        # `:200`
        var range_pos = (
            Int(workload_info_cta.offset_blockid) * Self.TPB
            + slot % Self.TPB
        )
        # `:201-203`
        if range_pos >= work_item.instances.count:
            return Self.Elem(Int64(0), False, False)

        # `:203-206`
        var row = self.row_ids[
            unsafe_offset = work_item.instances.begin + range_pos
        ]
        var goes_left = self.value(row, split.colid) <= split.quesval
        return Self.Elem(
            Int64(1) if goes_left else Int64(0), True, goes_left
        )

    @always_inline
    def store(self, slot: Int, state: Self.Elem):
        """`NodeSplitPartitionWriter::operator()`, `:97-114`."""
        # `:99`
        comptime if Self.sabotage != 5:
            if not state.valid_row:
                return

        # `:101-105`
        ref workload_info_cta = self.workload_info[
            unsafe_offset = slot // Self.TPB
        ]
        var nid = workload_info_cta.nodeid
        ref work_item = self.work_items[unsafe_offset = Int(nid)]
        var split = self.splits[unsafe_offset = Int(nid)]

        # `:107-108`
        var range_start = work_item.instances.begin
        var range_pos = (
            Int(workload_info_cta.offset_blockid) * Self.TPB
            + slot % Self.TPB
        )

        # `:110-114`
        var row = self.row_ids[unsafe_offset = range_start + range_pos]
        comptime off = 0 if Self.sabotage == 4 else 1
        var rank = (
            Int(state.left_count) - off
        ) if state.goes_left else range_pos - Int(state.left_count)
        var local_left_count = Int(split.local_nLeft)
        var out_idx = range_start + (
            rank if state.goes_left else local_left_count + rank
        )
        self.partition_row_ids[unsafe_offset=out_idx] = row


struct NodeSplitPartitionOpsSampled[
    dtype: DType, label_dtype: DType, TPB: Int, sabotage: Int = 0
](ScanByKeyOps):
    """DEVIATION 2001's partition functor: `NodeSplitPartitionOps` plus
    the sampled-order label (and weight) streams, moved WITH the row.

    The mechanism keeps `labels_s[i] == labels[row_ids[i]]` at every
    point, so the histogram and leaf kernels read labels sequentially at
    the loop index instead of gathering `labels[row]`. That invariant
    survives a split only if the label stream is re-permuted alongside
    `row_ids` UNDER THE SAME GUARD IN THE SAME KERNEL -- two
    independently guarded passes could desync on an invalid/leaf node
    and the leaf pass would read garbage. `store` below therefore writes
    `partition_labels[out_idx]` beside `partition_row_ids[out_idx]`,
    behind the one `state.valid_row` early-return both share; the
    copy-back twin (`node_split_copy_back_sampled_kernel`) moves both
    behind the one `split.IsValid()` guard.

    `key`/`load` are the base functor's, delegated; `store` recomputes
    the base's placement (their `:97-114`) once and scatters all the
    streams from it. `sabotage` forwards to the base semantics: 4 and 5
    behave exactly as documented on `NodeSplitPartitionOps`, and the
    label/weight writes sit behind the same (sabotaged) guard and rank,
    so a sabotage that shifts the row shifts its label with it.
    """

    comptime Elem = NodeSplitPartitionState

    var base: NodeSplitPartitionOps[Self.dtype, Self.TPB, Self.sabotage]
    # DEVIATION 2001 -- the sampled-order stat streams. `labels_s` /
    # `sample_weight_s` are what `dataset.labels` / `.sample_weight`
    # already point at under the flag (the builder repointed them after
    # the per-tree gather); they are carried by name so `store` reads
    # them without a `DatasetView`.
    var labels_s: MutPointer[Scalar[Self.label_dtype], MutUntrackedOrigin]
    var sample_weight_s: MutPointer[Float32, MutUntrackedOrigin]
    var partition_labels: MutPointer[
        Scalar[Self.label_dtype], MutUntrackedOrigin
    ]
    var partition_sample_weight: MutPointer[Float32, MutUntrackedOrigin]
    # Their `sample_weight == nullptr`, as in `DatasetView`: when False
    # the weight stream is inert and only labels move.
    var move_weights: Bool

    @always_inline
    def __init__(
        out self,
        dataset: DatasetView[Self.dtype, Self.label_dtype],
        work_items: MutPointer[NodeWorkItem, MutUntrackedOrigin],
        splits: MutPointer[Split[Self.dtype], MutUntrackedOrigin],
        workload_info: MutPointer[WorkloadInfo, MutUntrackedOrigin],
        partition_row_ids: MutPointer[Int32, MutUntrackedOrigin],
        partition_labels: MutPointer[
            Scalar[Self.label_dtype], MutUntrackedOrigin
        ],
        partition_sample_weight: MutPointer[Float32, MutUntrackedOrigin],
    ):
        self.base = NodeSplitPartitionOps[
            Self.dtype, Self.TPB, Self.sabotage
        ](dataset, work_items, splits, workload_info, partition_row_ids)
        self.labels_s = dataset.labels
        self.sample_weight_s = dataset.sample_weight
        self.partition_labels = partition_labels
        self.partition_sample_weight = partition_sample_weight
        self.move_weights = dataset.has_sample_weight

    @always_inline
    def key(self, slot: Int) -> Int32:
        return self.base.key(slot)

    @always_inline
    def load(self, slot: Int) -> Self.Elem:
        return self.base.load(slot)

    @always_inline
    def store(self, slot: Int, state: Self.Elem):
        """The base `store` (`:97-114`) with the label/weight scatter
        added at the SAME `out_idx` behind the SAME guard."""
        # `:99`
        comptime if Self.sabotage != 5:
            if not state.valid_row:
                return

        # `:101-105`
        ref workload_info_cta = self.base.workload_info[
            unsafe_offset = slot // Self.TPB
        ]
        var nid = workload_info_cta.nodeid
        ref work_item = self.base.work_items[unsafe_offset = Int(nid)]
        var split = self.base.splits[unsafe_offset = Int(nid)]

        # `:107-108`
        var range_start = work_item.instances.begin
        var range_pos = (
            Int(workload_info_cta.offset_blockid) * Self.TPB
            + slot % Self.TPB
        )

        # `:110-114`
        var src_idx = range_start + range_pos
        var row = self.base.row_ids[unsafe_offset=src_idx]
        comptime off = 0 if Self.sabotage == 4 else 1
        var rank = (
            Int(state.left_count) - off
        ) if state.goes_left else range_pos - Int(state.left_count)
        var local_left_count = Int(split.local_nLeft)
        var out_idx = range_start + (
            rank if state.goes_left else local_left_count + rank
        )
        self.base.partition_row_ids[unsafe_offset=out_idx] = row
        # DEVIATION 2001 -- the row's label moves with it, keeping
        # `labels_s[i] == labels[row_ids[i]]` through the split.
        self.partition_labels[unsafe_offset=out_idx] = self.labels_s[
            unsafe_offset=src_idx
        ]
        if self.move_weights:
            self.partition_sample_weight[
                unsafe_offset=out_idx
            ] = self.sample_weight_s[unsafe_offset=src_idx]


def node_split_copy_back_kernel[
    dtype: DType, label_dtype: DType, TPB: Int, sabotage: Int = 0
](
    argsp: MutPointer[NodeSplitArgs[dtype, label_dtype], MutAnyOrigin],
    work_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    splits: MutPointer[Split[dtype], MutAnyOrigin],
    workload_info: MutPointer[WorkloadInfo, MutAnyOrigin],
    partition_row_ids: MutPointer[Int32, MutAnyOrigin],
):
    """`nodeSplitCopyBackKernel`, `:117-142`.

    Their comment at `:116-117`: "Copy back only ranges for nodes that
    actually split. Leaf/invalid nodes keep their existing row-id order
    because the scan writer skips them too."

    `sabotage` is a CHECK HOOK; 6 drops the `split.IsValid()` early return
    at `:127`, so an invalid node's range is overwritten with whatever
    `partition_row_ids` happens to hold -- exactly the corruption their
    guard exists to prevent, and exactly what a check that only inspects
    the nodes that DID split cannot see.
    """
    # DEVIATION 1893: the copy-back reads exactly ONE dataset field
    # (`row_ids`, `:139`), so exactly one pointer loads.
    var row_ids = argsp[unsafe_offset=0].dataset.row_ids

    # `:123-127`
    ref workload_info_cta = workload_info[unsafe_offset = Int(block_idx.x)]
    var nid = workload_info_cta.nodeid
    ref work_item = work_items[unsafe_offset = Int(nid)]
    var split = splits[unsafe_offset = Int(nid)]
    comptime if sabotage != 6:
        if not split.IsValid():
            return

    # `:129-141`
    var range_start = work_item.instances.begin
    var range_len = work_item.instances.count
    var range_pos = (
        Int(workload_info_cta.offset_blockid) * Int(block_dim.x)
        + Int(thread_idx.x)
    )
    if range_pos < range_len:
        var idx = range_start + range_pos
        row_ids[unsafe_offset=idx] = partition_row_ids[unsafe_offset=idx]


def node_split_copy_back_sampled_kernel[
    dtype: DType, label_dtype: DType, TPB: Int, sabotage: Int = 0
](
    argsp: MutPointer[NodeSplitArgs[dtype, label_dtype], MutAnyOrigin],
    work_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    splits: MutPointer[Split[dtype], MutAnyOrigin],
    workload_info: MutPointer[WorkloadInfo, MutAnyOrigin],
    partition_row_ids: MutPointer[Int32, MutAnyOrigin],
    partition_labels: MutPointer[Scalar[label_dtype], MutAnyOrigin],
    partition_sample_weight: MutPointer[Float32, MutAnyOrigin],
):
    """DEVIATION 2001's copy-back: `node_split_copy_back_kernel` above
    with the label (and weight) stream copied back BESIDE the row ids,
    behind the SAME `split.IsValid()` guard and the SAME range test --
    one kernel, one guard, no way for the streams to desync. Leaf and
    invalid nodes keep their existing order in ALL streams, exactly as
    the scan writer skipped them in all streams.

    `dataset.labels` / `dataset.sample_weight` in the args blob already
    point at the sampled-order copies (the builder repointed them after
    the per-tree gather), so the destinations need no extra plumbing;
    the two partition twins arrive as arguments, as `partition_row_ids`
    does. `sabotage` 6 drops the `IsValid()` early return, exactly as on
    the base kernel -- and corrupts all the streams together, which is
    the point.
    """
    ref args = argsp[unsafe_offset=0]
    var row_ids = args.dataset.row_ids
    var labels_s = args.dataset.labels
    var sample_weight_s = args.dataset.sample_weight
    var move_weights = args.dataset.has_sample_weight

    # `:123-127`
    ref workload_info_cta = workload_info[unsafe_offset = Int(block_idx.x)]
    var nid = workload_info_cta.nodeid
    ref work_item = work_items[unsafe_offset = Int(nid)]
    var split = splits[unsafe_offset = Int(nid)]
    comptime if sabotage != 6:
        if not split.IsValid():
            return

    # `:129-141`
    var range_start = work_item.instances.begin
    var range_len = work_item.instances.count
    var range_pos = (
        Int(workload_info_cta.offset_blockid) * Int(block_dim.x)
        + Int(thread_idx.x)
    )
    if range_pos < range_len:
        var idx = range_start + range_pos
        row_ids[unsafe_offset=idx] = partition_row_ids[unsafe_offset=idx]
        labels_s[unsafe_offset=idx] = partition_labels[unsafe_offset=idx]
        if move_weights:
            sample_weight_s[unsafe_offset=idx] = partition_sample_weight[
                unsafe_offset=idx
            ]


# TOMBSTONE: MOJOLEARN_AFT_F04 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_AFT_F04.patch; record in docs/TOMBSTONES.md.


struct NodeSplitScratch[
    dtype: DType,
    TPB: Int,
    label_dtype: DType = DType.int32,
    sampled_labels: Bool = False,
](Movable):
    """The buffers `launch_node_split_kernel` needs and must not allocate.

    Theirs come from `rmm::exec_policy(builder_stream)`'s async resource
    at `:167`, i.e. from a pool that is also not a fresh `cudaMalloc`. The
    sizes are DEVIATION 127's shadow counter plus
    `core/scan_by_key`'s four scratch buffers plus DEVIATION 128a's two
    argument blobs; construct once per `Builder`, at the maxima the batch
    can reach, and pass every level.

    DEVIATION 2001 (`sampled_labels`, default False = the pre-2001
    scratch, byte for byte): when the builder keeps sampled-order
    label/weight copies, the partition needs twins of
    `partition_row_ids` for them -- they belong here by this struct's
    own charter, and NOT in `WorkspaceLayout`, whose arena stays
    byte-for-byte cuML's `assignWorkspace` sizing (builder_check
    compares them). The twins are `Optional` so the default arm
    allocates NOTHING; `label_dtype` types them and is otherwise inert.
    The ops staging trio is sized off whichever functor the flag
    selects, since the sampled functor is strictly larger.
    """

    comptime Ops = NodeSplitPartitionOps[Self.dtype, Self.TPB]
    comptime OpsS = NodeSplitPartitionOpsSampled[
        Self.dtype, Self.label_dtype, Self.TPB
    ]

    var local_nleft: DeviceBuffer[DType.int32]
    var states: DeviceBuffer[DType.uint8]
    var heads: DeviceBuffer[DType.uint8]
    var block_agg: DeviceBuffer[DType.uint8]
    var block_head: DeviceBuffer[DType.uint8]
    var ops_host: HostBuffer[DType.uint8]
    # DEVIATION 1917 -- `DeviceArgs`'s compare-then-skip, applied to the
    # per-batch ops functor. The blob's only per-batch byte is the
    # workload pointer (it moves with the packed span's `cur_wl_rel`,
    # DEVIATION 1908, quantized to 512-byte steps); every batch whose
    # live work-item count lands in the same 512-byte bucket produces
    # byte-identical ops and the copy is skipped. `ops_cmp` stages the
    # candidate; both pinned buffers are zero-filled once so padding is
    # stable on both sides (a spurious mismatch costs a copy, never
    # skips a change).
    var ops_cmp: HostBuffer[DType.uint8]
    var ops_staged: Bool
    # lane idn-regress: `ops_host` is a ring of ARGS_RING slots of
    # `ops_bytes` (see `stage_ops`)
    var ops_bytes: Int
    var ops_cur: Int
    var ops_used: Int
    var ops_dev: DeviceBuffer[DType.uint8]
    # DEVIATION 2001 -- `partition_row_ids`' label/weight twins, present
    # only under `sampled_labels` (None otherwise, zero allocation).
    var partition_labels: Optional[DeviceBuffer[Self.label_dtype]]
    var partition_sample_weight: Optional[DeviceBuffer[DType.float32]]

    def __init__(
        out self,
        ctx: DeviceContext,
        max_slots: Int,
        max_work_items: Int,
        max_rows: Int = 1,
    ) raises:
        comptime SCAN_TPB = Self.TPB
        var n_blocks = ceildiv(max_slots, SCAN_TPB)
        # DEVIATION 2001: the staging trio holds whichever functor the
        # flag selects. `OPS_BYTES == size_of[Ops]()` when the flag is
        # off, so the default arm's sizes are untouched.
        comptime OPS_BYTES = size_of[
            Self.OpsS
        ]() if Self.sampled_labels else size_of[Self.Ops]()
        self.local_nleft = ctx.enqueue_create_buffer[DType.int32](
            max_work_items if max_work_items > 0 else 1
        )
        self.states = ctx.enqueue_create_buffer[DType.uint8](
            scan_by_key_temp_bytes[Self.Ops, SCAN_TPB](max_slots) + 1
        )
        self.heads = ctx.enqueue_create_buffer[DType.uint8](max_slots + 1)
        self.block_agg = ctx.enqueue_create_buffer[DType.uint8](
            scan_by_key_block_agg_bytes[Self.Ops, SCAN_TPB](max_slots) + 1
        )
        self.block_head = ctx.enqueue_create_buffer[DType.uint8](
            n_blocks + 1
        )
        self.ops_host = ctx.enqueue_create_host_buffer[DType.uint8](
            OPS_BYTES * ARGS_RING
        )
        self.ops_bytes = OPS_BYTES
        self.ops_cur = 0
        self.ops_used = 0
        self.ops_cmp = ctx.enqueue_create_host_buffer[DType.uint8](
            OPS_BYTES
        )
        self.ops_staged = False
        self.ops_dev = ctx.enqueue_create_buffer[DType.uint8](OPS_BYTES)
        comptime if Self.sampled_labels:
            self.partition_labels = Optional(
                ctx.enqueue_create_buffer[Self.label_dtype](
                    max_rows if max_rows > 0 else 1
                )
            )
            self.partition_sample_weight = Optional(
                ctx.enqueue_create_buffer[DType.float32](
                    max_rows if max_rows > 0 else 1
                )
            )
        else:
            self.partition_labels = Optional[
                DeviceBuffer[Self.label_dtype]
            ]()
            self.partition_sample_weight = Optional[
                DeviceBuffer[DType.float32]
            ]()
        var hp = self.ops_host.unsafe_ptr()
        var cp = self.ops_cmp.unsafe_ptr()
        for i in range(OPS_BYTES * ARGS_RING):  # small-loop(OPS_BYTES * ARGS_RING: launch-argument bytes): zero-fills the staging ring once
            hp.unsafe_store(i, UInt8(0))
        for i in range(OPS_BYTES):
            cp.unsafe_store(i, UInt8(0))

    def stage_ops(mut self, ctx: DeviceContext, nbytes: Int) raises:
        """DEVIATION 1917's stage, byte-compare, skip for the node-split
        ops (`ops_cmp` holds the candidate), through the staging ring
        (lane idn-regress): a changed value goes to the NEXT slot, so no
        queued copy's source is overwritten, and the queue is drained only
        when a slot comes round again (box-run-2 drained on every change)."""
        var cp = self.ops_cmp.unsafe_ptr()
        var hp = self.ops_host.unsafe_ptr().unsafe_offset(self.ops_cur * self.ops_bytes)
        if self.ops_staged:
            var same = True
            for i in range(nbytes):  # small-loop(nbytes: launch-argument bytes): compares one staged ops struct
                if hp.unsafe_load(i) != cp.unsafe_load(i):
                    same = False
                    break
            if same:
                return
        var nxt = (self.ops_cur + 1) % ARGS_RING if self.ops_staged else 0
        if self.ops_used >= ARGS_RING:
            ctx.synchronize()
            self.ops_used = 0
        var np_ = self.ops_host.unsafe_ptr().unsafe_offset(nxt * self.ops_bytes)
        for i in range(nbytes):  # small-loop(nbytes: launch-argument bytes): stages one ops struct
            np_.unsafe_store(i, cp.unsafe_load(i))
        log_launch_ctx(ctx, "xfer_nodesplit_ops")
        ctx.enqueue_copy(dst_buf=self.ops_dev, src_ptr=np_)
        self.ops_cur = nxt
        self.ops_used += 1
        self.ops_staged = True

    @always_inline
    def partition_labels_ptr(
        mut self,
    ) -> MutPointer[Scalar[Self.label_dtype], MutUntrackedOrigin]:
        """DEVIATION 2001; meaningful only under `sampled_labels`."""
        comptime assert Self.sampled_labels, (
            "partition_labels_ptr requires sampled_labels"
        )
        return (
            self.partition_labels.value()
            .unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    @always_inline
    def partition_sample_weight_ptr(
        mut self,
    ) -> MutPointer[Float32, MutUntrackedOrigin]:
        """DEVIATION 2001; meaningful only under `sampled_labels`."""
        comptime assert Self.sampled_labels, (
            "partition_sample_weight_ptr requires sampled_labels"
        )
        return (
            self.partition_sample_weight.value()
            .unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )


def launch_node_split_kernel[
    dtype: DType,
    label_dtype: DType,
    scratch_label_dtype: DType,
    sampled_labels: Bool, //,
    TPB: Int = TPB_DEFAULT,
    sabotage: Int = 0,
](
    ctx: DeviceContext,
    dataset: DatasetView[dtype, label_dtype],
    work_items: MutPointer[NodeWorkItem, MutUntrackedOrigin],
    splits: MutPointer[Split[dtype], MutUntrackedOrigin],
    workload_info: MutPointer[WorkloadInfo, MutUntrackedOrigin],
    n_blocks_dimx: Int,
    n_work_items: Int,
    partition_row_ids: MutPointer[Int32, MutUntrackedOrigin],
    mut scratch: NodeSplitScratch[
        dtype, TPB, scratch_label_dtype, sampled_labels
    ],
    argsp: MutPointer[NodeSplitArgs[dtype, label_dtype], MutUntrackedOrigin],
) raises:
    """`launchNodeSplitKernel`, `:144-212`, in their order.

    DEVIATION 1893: `argsp` is the caller's already-uploaded
    `NodeSplitArgs` blob (`DeviceArgs.upload`), staged once per batch in
    `builder.mojo` rather than re-copied here; `dataset` stays a
    parameter because the scan functor below is built from its fields.

    `sabotage` is a CHECK HOOK: 1, 2 and 3 are forwarded to
    `core/scan_by_key` (segment reset, inter-block carry, head flag);
    4 and 5 go to `NodeSplitPartitionOps`; 6 goes to the copy-back.

    DEVIATION 2001: `scratch_label_dtype` and `sampled_labels` are
    INFERRED from the scratch the caller holds, so no call site spells
    them and every pre-2001 call site (scratch defaults int32/False)
    compiles to the identical launcher. Under `sampled_labels` the scan
    functor becomes `NodeSplitPartitionOpsSampled` and the copy-back its
    twin, so the sampled-order label/weight streams move under the SAME
    guards in the SAME kernels as `row_ids` -- never as separately
    guarded passes. The sabotage forwarding is identical on both arms.
    """
    # `:153`
    if n_blocks_dimx == 0:
        return

    # `:155-160` -- `constexpr int reset_tpb = 128;`
    comptime RESET_TPB = 128
    var reset_grid = ceildiv(n_work_items, RESET_TPB)
    comptime k_reset = reset_local_left_counts_kernel[dtype]
    log_launch_ctx(ctx, "nodesplit_reset")
    ctx.enqueue_function[k_reset](
        splits.unsafe_origin_cast[MutAnyOrigin](),
        scratch.local_nleft.unsafe_ptr(),
        Int32(n_work_items),
        grid_dim=reset_grid if reset_grid > 0 else 1,
        block_dim=RESET_TPB,
    )

    # `:161-164`
    comptime count_sab = 1 if sabotage == 7 else 0
    comptime k_count = count_local_left_kernel[
        dtype, label_dtype, TPB, count_sab
    ]
    log_launch_ctx(ctx, "nodesplit_count_left")
    ctx.enqueue_function[k_count](
        argsp.unsafe_origin_cast[MutAnyOrigin](),
        work_items.unsafe_origin_cast[MutAnyOrigin](),
        splits.unsafe_origin_cast[MutAnyOrigin](),
        workload_info.unsafe_origin_cast[MutAnyOrigin](),
        scratch.local_nleft.unsafe_ptr(),
        grid_dim=n_blocks_dimx,
        block_dim=TPB,
    )

    # DEVIATION 127: their 64-bit atomic landed straight in the field;
    # ours widens the shadow into it here, before `:113` reads it.
    comptime k_pub = publish_local_left_counts_kernel[dtype]
    log_launch_ctx(ctx, "nodesplit_publish")
    ctx.enqueue_function[k_pub](
        splits.unsafe_origin_cast[MutAnyOrigin](),
        scratch.local_nleft.unsafe_ptr(),
        Int32(n_work_items),
        grid_dim=reset_grid if reset_grid > 0 else 1,
        block_dim=RESET_TPB,
    )

    # `:166-206` -- the fused segmented scan. "Each slot corresponds to
    # one thread lane in the tiled workload_info layout. workload_info is
    # grouped by node, so scan-by-key resets ranks at node boundaries."
    var n_slots = n_blocks_dimx * TPB
    comptime ops_sab = 4 if sabotage == 4 else (5 if sabotage == 5 else 0)
    comptime scan_sab = sabotage if sabotage >= 1 and sabotage <= 3 else 0
    comptime copy_sab = 6 if sabotage == 6 else 0
    comptime if sampled_labels:
        # DEVIATION 2001's arm: the sampled functor and its copy-back
        # twin; everything else -- the 1917 staging, the scan, the
        # launch shape -- is the flag-off arm's, byte for byte, with
        # `OpsST` in `OpsT`'s place.
        comptime assert scratch_label_dtype == label_dtype, (
            "NodeSplitScratch label_dtype must match the dataset's under"
            " sampled_labels (DEVIATION 2001)"
        )
        comptime OpsST = NodeSplitPartitionOpsSampled[
            dtype, label_dtype, TPB, ops_sab
        ]
        var partition_labels = rebind[
            MutPointer[Scalar[label_dtype], MutUntrackedOrigin]
        ](scratch.partition_labels_ptr())
        var partition_sample_weight = scratch.partition_sample_weight_ptr()
        var ops = OpsST(
            dataset,
            work_items,
            splits,
            workload_info,
            partition_row_ids,
            partition_labels,
            partition_sample_weight,
        )
        # DEVIATION 1917, unchanged in shape: stage, byte-compare, skip.
        scratch.ops_cmp.unsafe_ptr().unsafe_bitcast[OpsST]()[
            unsafe_offset=0
        ] = ops
        scratch.stage_ops(ctx, size_of[OpsST]())
        var ops_ptr = (
            scratch.ops_dev.unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[OpsST]()
        )
        launch_inclusive_scan_by_key[OpsST, TPB, scan_sab](
            ctx,
            ops_ptr,
            n_slots,
            scratch.states,
            scratch.heads,
            scratch.block_agg,
            scratch.block_head,
        )

        # `:208-212`, with the label/weight streams copied back beside
        # the row ids IN THE SAME KERNEL (see the twin's docstring).
        comptime k_copy_s = node_split_copy_back_sampled_kernel[
            dtype, label_dtype, TPB, copy_sab
        ]
        log_launch_ctx(ctx, "nodesplit_copy_back")
        ctx.enqueue_function[k_copy_s](
            argsp.unsafe_origin_cast[MutAnyOrigin](),
            work_items.unsafe_origin_cast[MutAnyOrigin](),
            splits.unsafe_origin_cast[MutAnyOrigin](),
            workload_info.unsafe_origin_cast[MutAnyOrigin](),
            partition_row_ids.unsafe_origin_cast[MutAnyOrigin](),
            partition_labels.unsafe_origin_cast[MutAnyOrigin](),
            partition_sample_weight.unsafe_origin_cast[MutAnyOrigin](),
            grid_dim=n_blocks_dimx,
            block_dim=TPB,
        )
    else:
        comptime OpsT = NodeSplitPartitionOps[dtype, TPB, ops_sab]
        var ops = OpsT(
            dataset, work_items, splits, workload_info, partition_row_ids
        )
        # DEVIATION 1917: stage the candidate, compare against the bytes
        # the last enqueued copy sent, and skip the copy when they are
        # equal -- the in-order queue already delivered them, and this
        # batch's kernels are enqueued after that copy. See
        # `NodeSplitScratch.ops_cmp`.
        scratch.ops_cmp.unsafe_ptr().unsafe_bitcast[OpsT]()[
            unsafe_offset=0
        ] = ops
        scratch.stage_ops(ctx, size_of[OpsT]())
        var ops_ptr = (
            scratch.ops_dev.unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[OpsT]()
        )
        launch_inclusive_scan_by_key[OpsT, TPB, scan_sab](
            ctx,
            ops_ptr,
            n_slots,
            scratch.states,
            scratch.heads,
            scratch.block_agg,
            scratch.block_head,
        )

        # `:208-212` -- "The original row_ids buffer remains the source
        # during the scan, so copy back after it finishes."
        comptime k_copy = node_split_copy_back_kernel[
            dtype, label_dtype, TPB, copy_sab
        ]
        log_launch_ctx(ctx, "nodesplit_copy_back")
        ctx.enqueue_function[k_copy](
            argsp.unsafe_origin_cast[MutAnyOrigin](),
            work_items.unsafe_origin_cast[MutAnyOrigin](),
            splits.unsafe_origin_cast[MutAnyOrigin](),
            workload_info.unsafe_origin_cast[MutAnyOrigin](),
            partition_row_ids.unsafe_origin_cast[MutAnyOrigin](),
            grid_dim=n_blocks_dimx,
            block_dim=TPB,
        )


# ===========================================================================
# DEVIATION 2001 -- SAMPLED-ORDER LABELS (NOT theirs; 2026-09-01).
#
# cuML's histogram inner loop (`builder_kernels_impl.cuh:336-342`) and leaf
# kernel (`:233-238`) gather `labels[row_ids[i]]` -- and, weighted,
# `sample_weight[row_ids[i]]` (`objectives.cuh:158`, `:359`) -- PER ELEMENT
# PER LEVEL PER TREE: a 4-byte random gather beside the feature read the
# binned path (DEVIATION 314) already made sequentialish. Both GPU
# competitors keep PERMUTED STAT STREAMS instead of gathering: LightGBM and
# XGBoost move/regather through a partition index their hist kernels
# already hold, and CatBoost moves the stat columns themselves (the same
# design DEVIATION 1902 priced on the gbdt side). This deviation keeps a
# sampled-order copy: once per tree, after row sampling,
#
#     labels_s[i] = labels[row_ids[i]]        (sample_weight_s likewise)
#
# and at every split the copy is RE-PERMUTED ALONGSIDE `row_ids` -- by the
# scan writer (`NodeSplitPartitionOpsSampled.store`) and the copy-back twin
# (`node_split_copy_back_sampled_kernel`), under the SAME guards in the
# SAME kernels, never as separately guarded passes. The histogram and leaf
# loops then read labels sequentially at the loop index.
#
# BIT-IDENTITY ARGUMENT: `labels_s[i] == labels[row_ids[i]]` at every
# point, and every switched read replaces `labels[row]` with `labels_s[i]`
# at the SAME iteration `i` of the SAME loop on the SAME thread -- each
# thread reads the same VALUE at the same step, nothing reorders. All
# histogram accumulation is integer-atomic regardless (`bins.mojo`:
# `ClassificationBin` UInt32 `fetch_add`, `RegressionBin` fixed-point
# Int32), so the change is ADDRESS-ONLY. GATED 2026-09-01: the
# fingerprint pair flag-off vs flag-on was EQUAL on all 5 configs and the
# K4 twins (values matching the Aug 21 record), and the gather sabotage
# moved every downstream line (reach). Timing A/B still owed before the
# default flips.
#
# THE ORIGINAL `labels` ARRAY STAYS: the host-side OOB path
# (`compute_oob_score`, `randomforest.mojo`) reads original order and is
# untouched; only the per-tree `DatasetView`'s POINTER is repointed at the
# copy (`Builder.stage_sampled_order`).
#
# STAGED behind ONE comptime flag, `LABELS_SAMPLED_ORDER` in
# `randomforest.mojo`, DEFAULT FALSE -- every kernel/struct parameter here
# (`sampled_labels: Bool = False`, DEV 1902's defaulted-comptime pattern)
# defaults off, so the shipped build compiles the pre-2001 code and the
# default flips only on a measured bit-identical win (house rule 11).
#
# `sabotage` on the gather kernel is a CHECK HOOK and 0 is the only value
# a caller may pass. 1 poisons the copy AT the gather: every label lands
# as position 0's label (a broadcast, chosen over a multiplicative poison
# because a label is an INDEX into the histogram -- multiplying it walks
# out of the allocation instead of moving bins) and every gathered weight
# is doubled (multiplicative, exact in fp32, never absorbed). Under
# flag-on + sabotage=1 every fingerprint line downstream of the first
# histogram must MOVE; if any holds, the sampled path is not reached.
# ===========================================================================


# TOMBSTONE: MOJOLEARN_AFT_F05 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_AFT_F05.patch; record in docs/TOMBSTONES.md.


def gather_sampled_order_kernel[
    label_dtype: DType, TPB: Int, sabotage: Int = 0
](
    labels: MutPointer[Scalar[label_dtype], MutAnyOrigin],
    sample_weight: MutPointer[Float32, MutAnyOrigin],
    row_ids: MutPointer[Int32, MutAnyOrigin],
    labels_s: MutPointer[Scalar[label_dtype], MutAnyOrigin],
    sample_weight_s: MutPointer[Float32, MutAnyOrigin],
    n_sampled_rows: Int32,
    gather_weights: Int32,
):
    """DEVIATION 2001's once-per-tree gather (see the block above). One
    thread per sampled position; `gather_weights` is the runtime
    `has_sample_weight` (Int32 per the kernel-scalar rule)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_sampled_rows):
        var src = Int(row_ids[unsafe_offset=i])
        comptime if sabotage == 1:
            # SABOTAGE: broadcast position 0's row -- every label collapses.
            src = Int(row_ids[unsafe_offset=0])
        labels_s[unsafe_offset=i] = labels[unsafe_offset=src]
        if gather_weights != Int32(0):
            var w = sample_weight[unsafe_offset=src]
            comptime if sabotage == 1:
                # SABOTAGE: multiplicative, exact in fp32.
                w = w * Float32(2.0)
            sample_weight_s[unsafe_offset=i] = w


def launch_gather_sampled_order_kernel[
    label_dtype: DType, //, TPB: Int = TPB_DEFAULT, sabotage: Int = 0
](
    ctx: DeviceContext,
    labels: MutPointer[Scalar[label_dtype], MutUntrackedOrigin],
    sample_weight: MutPointer[Float32, MutUntrackedOrigin],
    row_ids: MutPointer[Int32, MutUntrackedOrigin],
    labels_s: MutPointer[Scalar[label_dtype], MutUntrackedOrigin],
    sample_weight_s: MutPointer[Float32, MutUntrackedOrigin],
    n_sampled_rows: Int,
    gather_weights: Bool,
) raises:
    """DEVIATION 2001: one small launch per tree, between the row
    sampler and the first batch. Loose pointer arguments rather than a
    DEVIATION 128a blob: this launches ONCE per tree, not per level."""
    if n_sampled_rows <= 0:
        return
    comptime k = gather_sampled_order_kernel[label_dtype, TPB, sabotage]
    log_launch_ctx(ctx, "gather_sampled_order")
    ctx.enqueue_function[k](
        labels.unsafe_origin_cast[MutAnyOrigin](),
        sample_weight.unsafe_origin_cast[MutAnyOrigin](),
        row_ids.unsafe_origin_cast[MutAnyOrigin](),
        labels_s.unsafe_origin_cast[MutAnyOrigin](),
        sample_weight_s.unsafe_origin_cast[MutAnyOrigin](),
        Int32(n_sampled_rows),
        Int32(1) if gather_weights else Int32(0),
        grid_dim=ceildiv(n_sampled_rows, TPB),
        block_dim=TPB,
    )


# ===========================================================================
# THE LEAF PASS -- `:213-241`, `:243-255`.
# ===========================================================================


@fieldwise_init
struct LeafArgs[O: ObjectiveLike](Copyable, Movable):
    """DEVIATION 128a's blob for `leafKernel`'s two by-value arguments,
    `objective` and `dataset` (`:216-217`)."""

    var objective: Self.O
    var dataset: DatasetView[Self.O.DataT, Self.O.LabelT]


def leaf_kernel[
    O: ObjectiveLike,
    TPB: Int,
    LEAF_SMEM_BIN_SLOTS: Int,
    sabotage: Int = 0,
    zero_fill: Bool = False,
    sampled_labels: Bool = False,
    cover: Bool = False,
](
    argsp: MutPointer[LeafArgs[O], MutAnyOrigin],
    tree: MutPointer[SparseTreeNode[O.DataT], MutAnyOrigin],
    instance_ranges: MutPointer[InstanceRange, MutAnyOrigin],
    leaves: MutPointer[Scalar[O.DataT], MutAnyOrigin],
):
    """`leafKernel`, `:213-241`.

    `cover` (NOT theirs; off for every launch but a weighted fit's, `builder.mojo` `set_leaf_predictions`): after
    the leaf vector is written, tid 0 of a LEAF's block stores the leaf's weight units (the integer total of its
    histogram's `WeightUnits`, over the planes of one output: the sum the leaf value was divided by) into its own
    slot of `instance_ranges` as the range's `count`. The device copy of the ranges is this pass's scratch (the host
    keeps its own list) and every thread of the block has finished reading the range by then (both `barrier()`s are
    behind it), so the store races with nothing. One integer sum over at most `num_outputs` bins and one store a
    leaf; no other instantiation changes (a comptime branch).

    One block per node of the batch. The shared histogram is
    `num_outputs` bins wide -- `IncrementHistogram(histogram, 1, 0,
    label, ...)` at `:234` passes `n_bins = 1` and `b = 0`, so
    `bins.cuh`'s offset `label * n_bins + b` is just `label` and the
    histogram is indexed by CLASS, not by bin. For regression
    `num_outputs` is 1 and the single bin accumulates the label sum.

    `LEAF_SMEM_BIN_SLOTS` is DEVIATION 103c's comptime cap on their
    runtime `smem_size = sizeof(BinT) * dataset.num_outputs`
    (`builder.cuh:654`).

    `sabotage` is a CHECK HOOK and 0 is the only value a caller may pass;
    1 writes the leaf vector at `leaves + node_id` instead of
    `leaves + num_outputs * node_id` (a mis-indexed write that is
    invisible when `num_outputs == 1` and when every node's vector is the
    same), and 2 drops the `IsLeaf()` early return at `:227` so that
    internal nodes get leaf values written over them.
    """
    # DEVIATION 1893: `ref` + member copies, not a whole-blob copy. The
    # two members are both live here (the objective's methods and the
    # dataset's row_ids/labels/num_outputs feed the loop), so they stay
    # register copies; only the dead blob materialization goes.
    ref args = argsp[unsafe_offset=0]
    var objective = args.objective.copy()
    var dataset = args.dataset.copy()

    # `:220-221` -- their `extern __shared__ char shared_memory[]` and the
    # `reinterpret_cast<BinT*>`. DEVIATION 103c.
    var histogram = stack_allocation[
        LEAF_SMEM_BIN_SLOTS, O.BinT, address_space = AddressSpace.SHARED
    ]()

    # `:222-224`
    var node_id = Int(block_idx.x)
    ref node = tree[unsafe_offset=node_id]
    ref range = instance_ranges[unsafe_offset=node_id]
    # DEVIATION 1918 -- the zero fill their `builder.cuh:659-660` memset
    # performs, fused: each block zeroes ITS OWN node's slot before the
    # `IsLeaf` early return, so an internal node's slot ends 0 exactly as
    # the memset left it, and a leaf's zeros are overwritten by
    # `SetLeafVector` below -- ordered by the two `barrier()`s every
    # thread of a leaf block already passes before tid 0 writes. One
    # block owns one slot, so no cross-block order exists to depend on.
    # OFF by default; only `builder.mojo`'s `set_leaf_predictions` (which
    # drops its memset with this flag) turns it on, so every check's
    # direct launch keeps the pre-1918 contract.
    comptime if zero_fill:
        var z = Int(thread_idx.x)
        while z < Int(dataset.num_outputs):
            leaves[
                unsafe_offset = Int(dataset.num_outputs) * node_id + z
            ] = Scalar[O.DataT](0)
            z += Int(block_dim.x)
    # `:227`
    comptime if sabotage != 2:
        if not node.IsLeaf():
            return


    # `:228-232`
    var tid = Int(thread_idx.x)
    var i = tid
    while i < Int(dataset.num_outputs):
        histogram[unsafe_offset=i] = O.BinT()
        i += Int(block_dim.x)
    barrier()

    # `:233-238`. `sampled_labels` is DEVIATION 2001: `dataset.labels`
    # then points at the sampled-order copy (`labels_s[j] ==
    # labels[row_ids[j]]`, maintained through every split's
    # re-permutation), so the label -- and the weight index inside
    # `IncrementHistogram` -- reads sequentially at the position `j` and
    # the `row_ids` gather goes entirely. Address-only, same values.
    # (lane w520-s4a) a single-output regression leaf also keeps its fixed-point second moment (below)
    comptime LEAF_MOMENTS = (not O.BinT.is_classification) and O.labels_are_planes
    var m_q = Int64(0)
    var m_z = Int64(0)
    var m_bad = Int32(0)
    var j = range.begin + tid
    while j < range.begin + range.count:
        var label: Scalar[O.LabelT]
        var stat_idx: Int32
        comptime if sampled_labels:
            label = dataset.labels[unsafe_offset=j]
            stat_idx = Int32(j)
        else:
            var row = dataset.row_ids[unsafe_offset=j]
            label = dataset.labels[unsafe_offset = Int(row)]
            stat_idx = row
        objective.IncrementHistogram(
            histogram, Int32(1), Int32(0), label, dataset, stat_idx
        )
        comptime if LEAF_MOMENTS:
            # THE LEAF'S SECOND MOMENT (lane w520-s4a, tree_'s impurity): beside the label sum, the same row's
            # fixed-point label q (the histogram's own `_quantize`, so the sum below IS the bin's label sum) and
            # q * r, r the unweighted label at the same scale (q * r = w y^2 s^2; q * q for an unweighted fit).
            # Integers: the sums are the same in any order on every column. r past 2^31 marks the leaf.
            var lab32 = Float32(label)
            var wgt = Float32(1.0)
            comptime if O.BinT.weighted:
                if dataset.has_sample_weight:
                    wgt = dataset.sample_weight[unsafe_offset=Int(stat_idx)]
            var lscale = objective.Scales().label_scale
            var qn = Int64(_quantize(lab32 * wgt, lscale))
            var rf = lab32 * lscale
            if rf > Float32(2147483520.0) or rf < Float32(-2147483520.0):
                m_bad = Int32(1)
            else:
                m_q += qn
                m_z += qn * Int64(Int32(rf))
        j += Int(block_dim.x)
    barrier()
    comptime if LEAF_MOMENTS:
        var red_q = stack_allocation[TPB, Int64, address_space = AddressSpace.SHARED]()
        var red_z = stack_allocation[TPB, Int64, address_space = AddressSpace.SHARED]()
        var red_b = stack_allocation[TPB, Int32, address_space = AddressSpace.SHARED]()
        red_q[unsafe_offset=tid] = m_q
        red_z[unsafe_offset=tid] = m_z
        red_b[unsafe_offset=tid] = m_bad
        barrier()
        var step = TPB // 2
        while step > 0:
            if tid < step:
                red_q[unsafe_offset=tid] = red_q[unsafe_offset=tid] + red_q[unsafe_offset=tid + step]
                red_z[unsafe_offset=tid] = red_z[unsafe_offset=tid] + red_z[unsafe_offset=tid + step]
                red_b[unsafe_offset=tid] = red_b[unsafe_offset=tid] | red_b[unsafe_offset=tid + step]
            barrier()
            step //= 2
        if tid == 0:
            # the leaf's [q sum, q r sum] in its own device range (this pass's scratch, as `cover` uses it; the host
            # reads them back in the leaves' drain): `begin` the second moment (Int64.MIN marked), `count` the label
            # sum in its low 32 bits (above them the weight units a weighted leaf's `cover` keeps)
            instance_ranges[unsafe_offset=node_id].begin = Int(Int64.MIN) if red_b[unsafe_offset=0] != Int32(0) else Int(red_z[unsafe_offset=0])
            instance_ranges[unsafe_offset=node_id].count = Int(red_q[unsafe_offset=0] & Int64(0xFFFFFFFF))

    # `:239-241`
    if tid == 0:
        comptime scale = 1 if sabotage == 1 else 0
        var out_off = (
            node_id if scale == 1 else Int(dataset.num_outputs) * node_id
        )
        # `O.leaf_reads_self` (lane trees-multi2): the multi-output regressor's leaf reads its per-output scales from
        # the objective; every other objective's instantiation is the static call below, unchanged (comptime).
        comptime if O.leaf_reads_self:
            objective.SetLeafVectorOwn(
                histogram,
                dataset.num_outputs,
                leaves.unsafe_offset(out_off),
                objective.Scales(),
            )
        else:
            O.SetLeafVector(
                histogram,
                dataset.num_outputs,
                leaves.unsafe_offset(out_off),
                objective.Scales(),
            )
        comptime if cover:
            # The planes of ONE output: every plane of a single-output objective (its classes, or the one regression
            # plane); a multi-output objective (`labels_are_planes` False) holds each row once per output, so the
            # first output's planes: `stride` class planes (the stride travels in `label_scale`,
            # multi_output_objective.mojo), or the first target's one regression plane.
            var cover_planes = Int(dataset.num_outputs)
            comptime if not O.labels_are_planes:
                cover_planes = 1
                comptime if O.BinT.is_classification:
                    cover_planes = Int(objective.Scales().label_scale)
                    if cover_planes < 1:
                        cover_planes = 1
            var cover_units = Int32(0)
            var cover_at = 0
            while cover_at < cover_planes:
                cover_units += histogram[unsafe_offset=cover_at].WeightUnits()
                cover_at += 1
            # the one word, not the two-field struct: with the struct's store Apple's `air-lld` crashes on the library
            # (segmentation fault at the link, 2026-12-16; docs/MODULAR_ASKS.md)
            comptime if LEAF_MOMENTS:
                # (lane w520-s4a) the units above the label sum's low 32 bits, one word
                instance_ranges[unsafe_offset=node_id].count = (Int(cover_units) << 32) | (
                    instance_ranges[unsafe_offset=node_id].count & 0xFFFFFFFF)
            else:
                instance_ranges[unsafe_offset=node_id].count = Int(cover_units)


def leaf_target_moments_kernel[O: ObjectiveLike, TPB: Int, sampled_labels: Bool = False](
    argsp: MutPointer[LeafArgs[O], MutAnyOrigin],
    tree: MutPointer[SparseTreeNode[O.DataT], MutAnyOrigin],
    instance_ranges: MutPointer[InstanceRange, MutAnyOrigin],
    out_moments: MutPointer[Int64, MutAnyOrigin],
):
    """THE LEAVES' MOMENTS OF A MULTI-OUTPUT REGRESSOR (lane w702; tree_'s impurity), a pass of its own that only such
    a fit launches (`O.leaf_reads_self`, `builder.mojo` `_enqueue_leaf_pass`): `leaf_kernel`'s single-output
    LEAF_MOMENTS target by target. One block a (node, target) pair: block b is target b % t of node b // t, t the
    dataset's outputs. The leaf's rows are split over the block's threads, each row's fixed-point label of the target
    (at the target's own scale, the word the leaf value sums) and its second moment added by `leaf_moment_add`
    (ensemble/leaf_moment_body.mojo, the host column's body too), then the block's integer sums, the same in any
    order. Writes two int64 words a pair at 2 * (node * t + target): the label sum, then the second moment, Int64.MIN
    when a label passed the 32-bit scale; an internal node's words 0. So `out_moments` holds 2 * nodes * t words.

    Reads the ranges as the host uploaded them: launched BEFORE `leaf_kernel`, whose `cover` form stores a leaf's
    weight units over its range's `count`."""
    ref args = argsp[unsafe_offset=0]
    var objective = args.objective.copy()
    var dataset = args.dataset.copy()
    var targets = Int(dataset.num_outputs)
    var pair = Int(block_idx.x)
    var node_id = pair // targets
    var target = pair - node_id * targets
    var tid = Int(thread_idx.x)
    ref node = tree[unsafe_offset=node_id]
    if not node.IsLeaf():
        if tid == 0:
            out_moments[unsafe_offset = 2 * pair] = Int64(0)
            out_moments[unsafe_offset = 2 * pair + 1] = Int64(0)
        return
    var begin = instance_ranges[unsafe_offset=node_id].begin
    var past = begin + instance_ranges[unsafe_offset=node_id].count
    var lscale = objective.TargetScale(target)
    var m_q = Int64(0)
    var m_z = Int64(0)
    var m_bad = Int32(0)
    var j = begin + tid
    while j < past:
        # the label word and the weight index as `leaf_kernel` reads them (DEVIATION 2001's sampled order)
        var label: Scalar[O.LabelT]
        var stat_idx: Int32
        comptime if sampled_labels:
            label = dataset.labels[unsafe_offset=j]
            stat_idx = Int32(j)
        else:
            var row = dataset.row_ids[unsafe_offset=j]
            label = dataset.labels[unsafe_offset = Int(row)]
            stat_idx = row
        var y = objective.TargetValue(label, target)
        var wgt = Float32(1.0)
        comptime if O.BinT.weighted:
            if dataset.has_sample_weight:
                wgt = dataset.sample_weight[unsafe_offset=Int(stat_idx)]
        if leaf_moment_add(Int64(_quantize(y * wgt, lscale)), y * lscale, m_q, m_z):
            m_bad = Int32(1)
        j += Int(block_dim.x)
    var red_q = stack_allocation[TPB, Int64, address_space = AddressSpace.SHARED]()
    var red_z = stack_allocation[TPB, Int64, address_space = AddressSpace.SHARED]()
    var red_b = stack_allocation[TPB, Int32, address_space = AddressSpace.SHARED]()
    red_q[unsafe_offset=tid] = m_q
    red_z[unsafe_offset=tid] = m_z
    red_b[unsafe_offset=tid] = m_bad
    barrier()
    var step = TPB // 2
    while step > 0:
        if tid < step:
            red_q[unsafe_offset=tid] = red_q[unsafe_offset=tid] + red_q[unsafe_offset=tid + step]
            red_z[unsafe_offset=tid] = red_z[unsafe_offset=tid] + red_z[unsafe_offset=tid + step]
            red_b[unsafe_offset=tid] = red_b[unsafe_offset=tid] | red_b[unsafe_offset=tid + step]
        barrier()
        step //= 2
    if tid == 0:
        out_moments[unsafe_offset = 2 * pair] = red_q[unsafe_offset=0]
        out_moments[unsafe_offset = 2 * pair + 1] = Int64.MIN if red_b[unsafe_offset=0] != Int32(0) else red_z[unsafe_offset=0]


def launch_leaf_target_moments_kernel[O: ObjectiveLike, TPB: Int = TPB_DEFAULT, sampled_labels: Bool = False](
    ctx: DeviceContext,
    tree: MutPointer[SparseTreeNode[O.DataT], MutUntrackedOrigin],
    instance_ranges: MutPointer[InstanceRange, MutUntrackedOrigin],
    out_moments: MutPointer[Int64, MutUntrackedOrigin],
    batch_size: Int,
    targets: Int,
    argsp: MutPointer[LeafArgs[O], MutUntrackedOrigin],
) raises:
    """`leaf_target_moments_kernel` over `batch_size` nodes: `batch_size * targets` blocks."""
    if batch_size <= 0 or targets <= 0:
        return
    comptime k = leaf_target_moments_kernel[O, TPB, sampled_labels]
    log_launch_ctx(ctx, "leaf_target_moments")
    ctx.enqueue_function[k](
        argsp.unsafe_origin_cast[MutAnyOrigin](),
        tree.unsafe_origin_cast[MutAnyOrigin](),
        instance_ranges.unsafe_origin_cast[MutAnyOrigin](),
        out_moments.unsafe_origin_cast[MutAnyOrigin](),
        grid_dim=batch_size * targets,
        block_dim=TPB,
    )


# DEVIATION 129a IS CLOSED. Until `objectives.mojo` declared
# `ObjectiveLike`, this file carried two forwarding adapters
# (`ClassificationObjective`, `RegressionObjective`) and each launcher had
# TWO overloads, one per concrete objective, because Mojo traits are
# nominal and there was nothing to dispatch on. The trait now lives beside
# the objectives, both conform to it, and the adapters and overloads are
# deleted -- which also un-blocks a generic `Builder` and therefore
# regression forests.

def launch_leaf_kernel[
    O: ObjectiveLike,
    TPB: Int = TPB_DEFAULT,
    LEAF_SMEM_BIN_SLOTS: Int = LEAF_SMEM_MAX_OUTPUTS,
    sabotage: Int = 0,
    zero_fill: Bool = False,
    sampled_labels: Bool = False,
    cover: Bool = False,
](
    ctx: DeviceContext,
    tree: MutPointer[SparseTreeNode[O.DataT], MutUntrackedOrigin],
    instance_ranges: MutPointer[InstanceRange, MutUntrackedOrigin],
    leaves: MutPointer[Scalar[O.DataT], MutUntrackedOrigin],
    batch_size: Int,
    smem_size: Int,
    argsp: MutPointer[LeafArgs[O], MutUntrackedOrigin],
) raises:
    """`launchLeafKernel`, `:243-255`. `int num_blocks = batch_size;`

    `cover`: `leaf_kernel`'s (each leaf's weight units left in its `instance_ranges` slot's `count`).

    DEVIATION 1893: `argsp` is the caller's already-uploaded `LeafArgs`
    blob (objective + dataset), staged once per tree in `builder.mojo`.
    DEVIATION 1894: the default blob is `LEAF_SMEM_MAX_OUTPUTS` slots,
    not 103a's 16 KiB carve-out.
    """
    if batch_size <= 0:
        return
    # DEVIATION 103c: their `smem_size` is still the caller's arithmetic
    # and is CHECKED against the instantiation rather than ignored.
    if smem_size > LEAF_SMEM_BIN_SLOTS * size_of[O.BinT]():
        raise Error(
            "launch_leaf_kernel: smem_size "
            + String(smem_size)
            + " exceeds LEAF_SMEM_BIN_SLOTS * size_of[BinT] = "
            + String(LEAF_SMEM_BIN_SLOTS * size_of[O.BinT]())
            + ": the leaf holds one slot per class or output, so a forest has at most that many classes"
        )
    comptime k = leaf_kernel[
        O, TPB, LEAF_SMEM_BIN_SLOTS, sabotage, zero_fill, sampled_labels, cover
    ]
    log_launch_ctx(ctx, "leaf")
    ctx.enqueue_function[k](
        argsp.unsafe_origin_cast[MutAnyOrigin](),
        tree.unsafe_origin_cast[MutAnyOrigin](),
        instance_ranges.unsafe_origin_cast[MutAnyOrigin](),
        leaves.unsafe_origin_cast[MutAnyOrigin](),
        grid_dim=batch_size,
        block_dim=TPB,
    )


@fieldwise_init
struct HistogramArgs[O: ObjectiveLike](Copyable, Movable):
    """DEVIATION 128a's blob for `buildHistogramsKernel`'s three by-value
    arguments: `dataset` (`:288`), `quantiles` (`:289`) and `objective`
    (`:292`)."""

    var dataset: DatasetView[Self.O.DataT, Self.O.LabelT]
    var quantiles: Quantiles[Self.O.DataT]
    var objective: Self.O


@always_inline
def _histogram_inner_loop[
    O: ObjectiveLike,
    ho: MutOrigin,
    ha: AddressSpace,
    qo: MutOrigin,
    qa: AddressSpace, //,
    sabotage: Int = 0,
    sampled_labels: Bool = False,
](
    objective: O,
    dataset: DatasetView[O.DataT, O.LabelT],
    histogram: MutPointer[O.BinT, ho, address_space=ha],
    quantiles_for_split: MutPointer[Scalar[O.DataT], qo, address_space=qa],
    col: Int32,
    n_bins: Int32,
    range_start: Int,
    end: Int,
    tid: Int,
    stride: Int,
):
    """`:336-342`, their grid-stride accumulation loop:

        for (auto i = range_start + tid; i < end; i += stride) {
          auto row   = dataset.row_ids[i];
          auto data  = dataset.value(row, col);
          auto label = dataset.labels[row];
          IdxT start = lower_bound(quantiles_for_split, n_bins, data);
          objective.IncrementHistogram(histogram, n_bins, start, label,
                                       dataset, row);
        }

    One function rather than two copies because their `histogram` and
    `quantiles_for_split` are ONE pointer pair that points either into
    shared memory or into global memory (`:322-333`); Mojo carries the
    address space in the type, so the two arms are two instantiations of
    this and the source is written once, as theirs is.

    `sabotage` is a CHECK HOOK: 3 replaces the bin search with a constant
    0, so every instance lands in bin 0 of its class.

    DEVIATION 2001 (`sampled_labels`, default False = their code): when
    the caller keeps a sampled-order copy of the labels (and weights) --
    `labels_s[i] == labels[row_ids[i]]` at every point, re-permuted
    alongside `row_ids` at every split -- `dataset.labels` POINTS AT that
    copy and the per-element label gather becomes a sequential read at
    the loop index `i`. The stat index handed to `IncrementHistogram`
    (whose only use of it is the `sample_weight` gather) is `i` for the
    same reason. Same VALUE at the same iteration on every thread, so
    the change is address-only; the accumulation is integer-atomic
    either way (`bins.mojo`).
    """
    var i = range_start + tid
    while i < end:
        var row = dataset.row_ids[unsafe_offset=i]
        var data = dataset.value(row, col)
        var label: Scalar[O.LabelT]
        var stat_idx: Int32
        comptime if sampled_labels:
            label = dataset.labels[unsafe_offset=i]
            stat_idx = Int32(i)
        else:
            label = dataset.labels[unsafe_offset = Int(row)]
            stat_idx = row
        var start = lower_bound_aspace(quantiles_for_split, n_bins, data)
        comptime if sabotage == 3:
            # SABOTAGE: the bin search never runs.
            start = Int32(0)
        objective.IncrementHistogram(
            histogram, n_bins, start, label, dataset, stat_idx
        )
        i += stride


@always_inline
def _histogram_inner_loop_binned[
    O: ObjectiveLike,
    ho: MutOrigin,
    ha: AddressSpace, //,
    sabotage: Int = 0,
    sampled_labels: Bool = False,
](
    objective: O,
    dataset: DatasetView[O.DataT, O.LabelT],
    histogram: MutPointer[O.BinT, ho, address_space=ha],
    col: Int32,
    n_bins: Int32,
    range_start: Int,
    end: Int,
    tid: Int,
    stride: Int,
):
    """DEVIATION 314's inner loop: their `:336-342` with the
    `lower_bound` (`:341`) replaced by the PRECOMPUTED index the search
    would return -- `DatasetView.bin_of`, a 1-byte read at the same
    offset `value()` gathers 4 bytes from. Identical bin, identical
    histogram, identical everything after.

    `sabotage=3` (constant bin 0) is honored here exactly as in the
    searching loop, so the check that proves the searching loop's reach
    proves this one's too.

    `sampled_labels` is DEVIATION 2001, exactly as in the searching
    loop above: the label (and the weight index) read sequentially at
    `i` instead of gathering at `row`. Address-only."""
    var i = range_start + tid
    while i < end:
        var row = dataset.row_ids[unsafe_offset=i]
        var start = dataset.bin_of(row, col)
        comptime if sabotage == 3:
            start = Int32(0)
        var label: Scalar[O.LabelT]
        var stat_idx: Int32
        comptime if sampled_labels:
            label = dataset.labels[unsafe_offset=i]
            stat_idx = Int32(i)
        else:
            label = dataset.labels[unsafe_offset = Int(row)]
            stat_idx = row
        objective.IncrementHistogram(
            histogram, n_bins, start, label, dataset, stat_idx
        )
        i += stride


def build_histograms_kernel[
    O: ObjectiveLike,
    TPB: Int,
    SMEM_BIN_SLOTS: Int,
    USE_GLOBAL_MEMORY_HISTOGRAM: Bool,
    sabotage: Int = 0,
    USE_BINNED: Bool = False,
    sampled_labels: Bool = False,
    SMEM_COPIES: Int = 1,
](
    argsp: MutPointer[HistogramArgs[O], MutAnyOrigin],
    histograms: MutPointer[O.BinT, MutAnyOrigin],
    max_n_bins: Int32,
    work_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    col_start: Int32,
    column_samples: MutPointer[Int32, MutAnyOrigin],
    workload_info: MutPointer[WorkloadInfo, MutAnyOrigin],
    small_rows: Int32,
):
    """`buildHistogramsKernel`, `:285-352`.

    THE COMPUTE CORE. Grid is 2D: `blockIdx.x` indexes the tiled
    `workload_info` (so one node may own many blocks), `blockIdx.y`
    indexes the column within this sampling round.

    `USE_GLOBAL_MEMORY_HISTOGRAM` is their `bool` kernel argument
    (`:294`) hoisted to comptime; DEVIATION 103b says why and what it
    costs. BOTH arms are reachable and both are separately checked.

    `sabotage` is a CHECK HOOK and 0 is the only value a caller may pass.
    1 drops `offset_blockid` from the starting `tid` (`:335`), so every
    block of a multi-block node re-reads the same slice and the node's
    tail is never read -- correct for any node small enough to get one
    block, wrong for every node that got more. 2 collapses the
    shared->global flush (`:346-351`) onto slot 0, which corrupts the
    SHARED arm only and leaves the global arm bit-identical. 3 is
    forwarded to the bin search.
    """
    comptime assert (
        SMEM_BIN_SLOTS * size_of[O.BinT]()
        <= TUNABLE_SPLIT_HISTOGRAM_DYNAMIC_SMEM_LIMIT_BYTES
    ), (
        "shared histogram blob exceeds"
        " tunable_split_histogram_dynamic_smem_limit_bytes (builder.cuh:163)"
    )

    # DEVIATION 1893: the prologue loads only what this kernel reads.
    # `dataset` and `objective` stay register copies -- their fields feed
    # every iteration of the inner loop (`:336-342`), which is where
    # their by-value parameters (`:288`, `:292`) also live. `Quantiles`
    # is NOT copied: its two members are loaded once each below, exactly
    # the two loads their `:308` and `:330` perform.
    ref args = argsp[unsafe_offset=0]
    var dataset = args.dataset.copy()
    var objective = args.objective.copy()

    # `:299-305`
    ref workload_info_cta = workload_info[unsafe_offset = Int(block_idx.x)]
    var nid = workload_info_cta.nodeid
    ref work_item = work_items[unsafe_offset = Int(nid)]
    var range_start = work_item.instances.begin
    var range_len = work_item.instances.count

    var offset_blockid = Int(workload_info_cta.offset_blockid)
    var num_blocks = Int(workload_info_cta.num_blocks)

    # `:307-310`
    var col_index = col_start + Int32(Int(block_idx.y))
    var col = column_samples[
        unsafe_offset = Int(nid) * Int(dataset.n_sampled_cols)
        + Int(col_index)
    ]
    var n_bins = args.quantiles.n_bins_array[unsafe_offset = Int(col)]
    # DEVIATION 1893: the quantile ARRAY pointer, loaded once; used by
    # the searching arms only, dead in the binned instantiations.
    var quantiles_array = args.quantiles.quantiles_array

    # `:312-320`
    var n_classes = objective.NumClasses()
    var end = range_start + range_len
    var histogram_len = Int(n_bins) * Int(n_classes)
    var histograms_offset = (
        (Int(nid) * Int(grid_dim.y) + Int(block_idx.y))
        * Int(max_n_bins)
        * Int(n_classes)
    )
    var global_histogram = histograms.unsafe_offset(histograms_offset)
    var stride = Int(block_dim.x) * num_blocks
    comptime tid_scale = 0 if sabotage == 1 else 1
    var tid = Int(thread_idx.x) + (
        tid_scale * offset_blockid
    ) * Int(block_dim.x)

    comptime if USE_GLOBAL_MEMORY_HISTOGRAM:
        # `:294`, `:317-318` -- `histogram = global_histogram` and
        # `quantiles_for_split = quantiles.quantiles_array + max_n_bins * col`.
        comptime if USE_BINNED:
            _histogram_inner_loop_binned[
                sabotage=sabotage, sampled_labels=sampled_labels
            ](
                objective,
                dataset,
                global_histogram,
                col,
                n_bins,
                range_start,
                end,
                tid,
                stride,
            )
        else:
            _histogram_inner_loop[
                sabotage=sabotage, sampled_labels=sampled_labels
            ](
                objective,
                dataset,
                global_histogram,
                quantiles_array.unsafe_offset(
                    Int(max_n_bins) * Int(col)
                ),
                col,
                n_bins,
                range_start,
                end,
                tid,
                stride,
            )
    else:
        # `:322-333` -- carve the shared blob, zero the histogram, copy
        # the quantiles in, then `__syncthreads()`. DEVIATION 103a.
        var histogram = stack_allocation[
            SMEM_BIN_SLOTS, O.BinT, address_space = AddressSpace.SHARED
        ]()
        var shared_quantiles = histogram.unsafe_offset(
            histogram_len
        ).unsafe_bitcast[Scalar[O.DataT]]()

        # DEVIATION 2012 -- P privatized copies of the LIVE cells, binned
        # arm only; `p_live` is uniform across the block (`histogram_len`
        # is), so every thread agrees on the layout. SMEM_COPIES == 1
        # compiles the original code exactly.
        comptime assert SMEM_COPIES >= 1, "SMEM_COPIES must be >= 1"
        comptime assert SMEM_COPIES == 1 or USE_BINNED, (
            "DEVIATION 2012 is scoped to the binned shared arm; the"
            " searching arm's quantile carve sits at histogram_len"
        )
        comptime assert (
            SMEM_COPIES == 1 or WARP_SIZE % SMEM_COPIES == 0
        ), "DEVIATION 2012 needs SMEM_COPIES to divide the SIMD width"
        var p_live = 1
        comptime if SMEM_COPIES > 1:
            p_live = SMEM_COPIES
            if histogram_len * SMEM_COPIES > SMEM_BIN_SLOTS:
                p_live = 1

        var i = Int(thread_idx.x)
        while i < histogram_len * p_live:
            histogram[unsafe_offset=i] = O.BinT()
            i += Int(block_dim.x)
        comptime if not USE_BINNED:
            # The quantile copy exists only for the bin SEARCH
            # (`:330-332`); the binned loop reads no quantiles.
            var b = Int(thread_idx.x)
            while b < Int(n_bins):
                shared_quantiles[unsafe_offset=b] = (
                    quantiles_array[
                        unsafe_offset = Int(max_n_bins) * Int(col) + b
                    ]
                )
                b += Int(block_dim.x)
        barrier()

        # `:336-342`
        comptime if USE_BINNED:
            # DEVIATION 2012 -- consecutive lane groups own consecutive
            # copies (CatBoost's `innerHistStart` assignment); copy 0 is
            # the whole histogram when p_live == 1.
            var my_histogram = histogram
            comptime if SMEM_COPIES > 1:
                if p_live > 1:
                    var copy_idx = (Int(thread_idx.x) % WARP_SIZE) // (
                        WARP_SIZE // p_live
                    )
                    my_histogram = histogram.unsafe_offset(
                        copy_idx * histogram_len
                    )
            _histogram_inner_loop_binned[
                sabotage=sabotage, sampled_labels=sampled_labels
            ](
                objective,
                dataset,
                my_histogram,
                col,
                n_bins,
                range_start,
                end,
                tid,
                stride,
            )
        else:
            _histogram_inner_loop[
                sabotage=sabotage, sampled_labels=sampled_labels
            ](
                objective,
                dataset,
                histogram,
                shared_quantiles,
                col,
                n_bins,
                range_start,
                end,
                tid,
                stride,
            )

        # `:344-351`
        barrier()
        var k = Int(thread_idx.x)
        while k < histogram_len:
            comptime dst = 0 if sabotage == 2 else 1
            comptime if SMEM_COPIES > 1:
                # DEVIATION 2012 -- sum the copies per cell (integer /
                # fixed-point adds: exact in any association), then the
                # SAME single global AtomicAdd as the original. The
                # accumulator starts at the Bin ZERO (`BinT()`, cuML's
                # default-construct) and every load stays an inline
                # operand -- never bound to a `var` -- per this file's
                # measured Metal trap.
                comptime p_flush_full = sabotage != 4
                var p_flush = p_live
                comptime if not p_flush_full:
                    # SABOTAGE: copy 0 alone reaches the flush; every
                    # cell fed by lanes of copies 1..p-1 undercounts.
                    p_flush = 1
                var acc = O.BinT()
                for c in range(p_flush):
                    acc = (
                        acc
                        + histogram[unsafe_offset = c * histogram_len + k]
                    )
                O.BinT.AtomicAdd(global_histogram.unsafe_offset(k * dst), acc)
            else:
                O.BinT.AtomicAdd(
                    global_histogram.unsafe_offset(k * dst),
                    histogram[unsafe_offset=k],
                )
            k += Int(block_dim.x)



comptime IDN_RF_HIST_SIMD_AGG = (
    BUILD_MODE == NUMERIC_IDENTICAL
    and not TARGET_HAS_APPLE_GPU
)
"""fam-forests (2026-10-04), IDENTICAL on NVIDIA and AMD: the warp
aggregation below (`HIST_SIMD_AGG_DEFAULT`) in the column-tile histogram.
A skewed column (Istella: the median column holds 74% of its rows in one
value) otherwise sends most of a warp to one shared-memory address, where
the atomics retry against each other. Unweighted bins only, whose fields
are integers: the same per-bin totals in another order, so no bit moves.
"""
# TOMBSTONE: MOJOLEARN_IDN_RF_HIST_SIMD_AGG_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_RF_HIST_SIMD_AGG_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_RF_HIST_SIMD_AGG_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_RF_HIST_SIMD_AGG_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path switch; EXP:2438 DELETED) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-38-trees.patch; record in docs/TOMBSTONES.md.

comptime HIST_SIMD_AGG_DEFAULT = (
    TARGET_HAS_APPLE_GPU
    or IDN_RF_HIST_SIMD_AGG
    or FAST_RF_HIST_SIMD_AGG  # fast NVIDIA/AMD default (fast_pass_switches.mojo); False in identical
)
"""Apple, FAST since 2026-09-25 and IDENTICAL since 2026-09-28: in the column-tile histogram, the lanes of a SIMD group
whose bin equals lane 0's bin add their contributions with one SIMD sum and
lane 0 issues ONE threadgroup atomic for them; the other lanes add as
before. Skewed columns (Istella: the median column holds 74% of its rows in
one value) otherwise serialize most of a SIMD group on one address. Only
unweighted bins, whose fields are integers: the per-bin totals are the same
integers in another order, so the histograms are bit-identical."""


def build_histograms_binned_columns_kernel[
    O: ObjectiveLike,
    TPB: Int,
    TILE: Int,
    SMEM_BIN_SLOTS: Int,
    sampled_labels: Bool = False,
    sabotage: Int = 0,
    SMEM_COPIES: Int = 1,
](
    argsp: MutPointer[HistogramArgs[O], MutAnyOrigin],
    histograms: MutPointer[O.BinT, MutAnyOrigin],
    max_n_bins: Int32,
    work_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    col_start: Int32,
    column_samples: MutPointer[Int32, MutAnyOrigin],
    workload_info: MutPointer[WorkloadInfo, MutAnyOrigin],
    columns_in_batch: Int32,
    small_rows: Int32,
):
    """Experimental binned column tile; unchanged integer BinT operations.

    Unlike cuML v26.08 builder_kernels_impl.cuh:285-352, each CTA handles
    TILE sampled columns. The row and label gather is shared across them.
    Global cells retain the original (node, column, class, bin) layout.
    No quantile copy exists in this binned-only kernel; shared storage is
    exactly TILE * max_n_bins * NumClasses bins, rounded up by the launcher.
    """
    comptime assert SMEM_COPIES == 1 or SMEM_COPIES == 2 or SMEM_COPIES == 4
    comptime assert WARP_SIZE % SMEM_COPIES == 0
    comptime assert SMEM_BIN_SLOTS * size_of[O.BinT]() <= 16384
    ref args = argsp[unsafe_offset=0]
    var dataset = args.dataset.copy()
    var objective = args.objective.copy()
    ref workload = workload_info[unsafe_offset=Int(block_idx.x)]
    var nid = Int(workload.nodeid)
    ref item = work_items[unsafe_offset=nid]
    var classes = Int(objective.NumClasses())
    var feature_stride = Int(max_n_bins) * classes
    var first = Int(block_idx.y) * TILE
    var live = min(TILE, Int(columns_in_batch) - first)
    var histogram = stack_allocation[
        SMEM_BIN_SLOTS, O.BinT, address_space=AddressSpace.SHARED
    ]()
    var replica_stride = live * feature_stride
    var replica = (Int(thread_idx.x) % WARP_SIZE) // (WARP_SIZE // SMEM_COPIES)
    var replica_offset = replica * replica_stride
    var k = Int(thread_idx.x)
    while k < replica_stride * SMEM_COPIES:
        histogram[unsafe_offset=k] = O.BinT()
        k += TPB
    barrier()
    var i = item.instances.begin + Int(thread_idx.x) + Int(workload.offset_blockid) * TPB
    var end = item.instances.begin + item.instances.count
    var stride = TPB * Int(workload.num_blocks)
    # `O.labels_are_planes` (lane trees-multioutput): the route below keys a cell by the raw label, so an objective
    # whose label word is a packed code (the multi-output objective) takes the per-row loop instead. True for every
    # single-output objective: their instantiation is unchanged.
    comptime AGG = (
        HIST_SIMD_AGG_DEFAULT and sabotage == 0 and not O.BinT.weighted and SMEM_COPIES == 1
        and O.labels_are_planes
    )
    comptime if AGG:
        # every lane runs the same trips so the SIMD sums see a full group
        var base = item.instances.begin + Int(workload.offset_blockid) * TPB
        var lid = Int(lane_id())
        var scale = objective.Scales().label_scale
        var hw = histogram.unsafe_bitcast[UInt32]()
        var hwi = histogram.unsafe_bitcast[Int32]()
        while base < end:
            var ii = base + Int(thread_idx.x)
            var valid = ii < end
            var row = Int32(0)
            var lab = Scalar[O.LabelT](0)
            if valid:
                row = dataset.row_ids[unsafe_offset=ii]
                comptime if sampled_labels:
                    lab = dataset.labels[unsafe_offset=ii]
                else:
                    lab = dataset.labels[unsafe_offset=Int(row)]
            comptime for lane in range(TILE):
                if lane < live:
                    var col = column_samples[unsafe_offset=nid * Int(dataset.n_sampled_cols) + Int(col_start) + first + lane]
                    var n_bins = args.quantiles.n_bins_array[unsafe_offset=Int(col)]
                    var key = Int32(-1)
                    if valid:
                        var b = dataset.bin_of(row, col)
                        comptime if O.BinT.is_classification:
                            key = Int32(Int(lab)) * n_bins + b
                        else:
                            key = b
                    var lead = _hist_shuffle_idx(key, UInt32(0))
                    var same = valid and key == lead
                    comptime if O.BinT.is_classification:
                        var cnt = _hist_warp_sum(UInt32(1) if same else UInt32(0))
                        var off = lane * feature_stride
                        if lid == 0 and lead >= 0:
                            _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                                hw.unsafe_offset(off + Int(lead)), cnt
                            )
                        if valid and not same:
                            _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                                hw.unsafe_offset(off + Int(key)), UInt32(1)
                            )
                    else:
                        var q = Int32(0)
                        if valid:
                            q = _quantize(Float32(lab), scale)
                        var qs = _hist_warp_sum(q if same else Int32(0))
                        var cnt = _hist_warp_sum(UInt32(1) if same else UInt32(0))
                        var off = 2 * lane * feature_stride
                        if lid == 0 and lead >= 0:
                            _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                                hwi.unsafe_offset(off + 2 * Int(lead)), qs
                            )
                            _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                                hw.unsafe_offset(off + 2 * Int(lead) + 1), cnt
                            )
                        if valid and not same:
                            _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                                hwi.unsafe_offset(off + 2 * Int(key)), q
                            )
                            _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                                hw.unsafe_offset(off + 2 * Int(key) + 1), UInt32(1)
                            )
            base += stride
        i = end
    while i < end:
        var row = dataset.row_ids[unsafe_offset=i]
        var label: Scalar[O.LabelT]
        var stat_idx: Int32
        comptime if sampled_labels:
            label = dataset.labels[unsafe_offset=i]
            stat_idx = Int32(i)
        else:
            label = dataset.labels[unsafe_offset=Int(row)]
            stat_idx = row
        comptime for lane in range(TILE):
            if lane < live:
                var col = column_samples[unsafe_offset=nid * Int(dataset.n_sampled_cols) + Int(col_start) + first + lane]
                var n_bins = args.quantiles.n_bins_array[unsafe_offset=Int(col)]
                var bin_index = dataset.bin_of(row, col)
                comptime if sabotage == 3:
                    bin_index = Int32(0)
                objective.IncrementHistogram(
                    histogram.unsafe_offset(replica_offset + lane * feature_stride), n_bins,
                    bin_index, label, dataset, stat_idx,
                )
        i += stride
    barrier()
    comptime for lane in range(TILE):
        if lane < live:
            var col = column_samples[unsafe_offset=nid * Int(dataset.n_sampled_cols) + Int(col_start) + first + lane]
            var live_bins = Int(args.quantiles.n_bins_array[unsafe_offset=Int(col)]) * classes
            var destination = (nid * Int(columns_in_batch) + first + lane) * feature_stride
            k = Int(thread_idx.x)
            while k < live_bins:
                comptime if SMEM_COPIES == 1:
                    O.BinT.AtomicAdd(
                        histograms.unsafe_offset(destination + k),
                        histogram[unsafe_offset=lane * feature_stride + k],
                    )
                else:
                    var acc = O.BinT()
                    comptime for copy in range(SMEM_COPIES):
                        acc = acc + histogram[unsafe_offset=copy * replica_stride + lane * feature_stride + k]
                    O.BinT.AtomicAdd(histograms.unsafe_offset(destination + k), acc)
                k += TPB


def launch_build_histograms_kernel[
    O: ObjectiveLike,
    TPB: Int = TPB_DEFAULT,
    SMEM_BIN_SLOTS: Int = default_smem_bin_slots[O.BinT](),
    sabotage: Int = 0,
    sampled_labels: Bool = False,
    SMEM_COPIES: Int = HIST_SMEM_COPIES_DEFAULT,
](
    ctx: DeviceContext,
    histograms: MutPointer[O.BinT, MutUntrackedOrigin],
    max_n_bins: Int,
    dataset: DatasetView[O.DataT, O.LabelT],
    work_items: MutPointer[NodeWorkItem, MutUntrackedOrigin],
    col_start: Int,
    column_samples: MutPointer[Int32, MutUntrackedOrigin],
    workload_info: MutPointer[WorkloadInfo, MutUntrackedOrigin],
    histogram_grid_x: Int,
    histogram_grid_y: Int,
    smem_config: SharedMemoryConfig,
    argsp: MutPointer[HistogramArgs[O], MutUntrackedOrigin],
    num_outputs: Int = 0,
    small_rows: Int = 0,
) raises:
    """`launchBuildHistogramsKernel`, `:396-421`.

    `small_rows` is unread since the T05 sweep (2026-11-15); kept in the
    kernel ABI that ensemble/checks launches directly.

    Their `dim3 histogram_grid` arrives as two Ints and their
    `split_smem_config.histogram_dynamic_smem_size` is not a launch
    argument here (DEVIATION 103a); the SAME
    `smem_config.use_global_memory_histogram` selects the arm
    (DEVIATION 103b).

    DEVIATION 1893: `argsp` is the caller's already-uploaded
    `HistogramArgs` blob (dataset + quantiles + objective), staged once
    per sampling round in `builder.mojo` -- the contents cannot move
    inside a round, so re-copying them per column block bought nothing.
    `dataset` stays a parameter for the `has_bins` dispatch below only.
    """
    if histogram_grid_x <= 0 or histogram_grid_y <= 0:
        return
    if smem_config.use_global_memory_histogram:
        if dataset.has_bins:
            # DEVIATION 314: same launch, the binned loop body.
            comptime kgb = build_histograms_kernel[
                O, TPB, 1, True, sabotage, True, sampled_labels
            ]
            log_launch_ctx(ctx, "histogram_global_binned")
            ctx.enqueue_function[kgb](
                argsp.unsafe_origin_cast[MutAnyOrigin](),
                histograms.unsafe_origin_cast[MutAnyOrigin](),
                Int32(max_n_bins),
                work_items.unsafe_origin_cast[MutAnyOrigin](),
                Int32(col_start),
                column_samples.unsafe_origin_cast[MutAnyOrigin](),
                workload_info.unsafe_origin_cast[MutAnyOrigin](),
                Int32(small_rows),
                grid_dim=(histogram_grid_x, histogram_grid_y),
                block_dim=TPB,
            )
            return
        comptime kg = build_histograms_kernel[
            O, TPB, 1, True, sabotage, False, sampled_labels
        ]
        log_launch_ctx(ctx, "histogram_global")
        ctx.enqueue_function[kg](
            argsp.unsafe_origin_cast[MutAnyOrigin](),
            histograms.unsafe_origin_cast[MutAnyOrigin](),
            Int32(max_n_bins),
            work_items.unsafe_origin_cast[MutAnyOrigin](),
            Int32(col_start),
            column_samples.unsafe_origin_cast[MutAnyOrigin](),
            workload_info.unsafe_origin_cast[MutAnyOrigin](),
            Int32(small_rows),
            grid_dim=(histogram_grid_x, histogram_grid_y),
            block_dim=TPB,
        )
    else:
        if dataset.has_bins:
            # NVIDIA and Apple use four-column tiles after exact Taxi/Istella
            # repeated-fit trials improved both datasets. HIP stays on the
            # original route pending its own trial.
            # TOMBSTONE: MOJOLEARN_RF_HIST_COLUMNS4_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
            # Restore: git apply experiments/removed/MOJOLEARN_RF_HIST_COLUMNS4_OFF.patch; record in docs/TOMBSTONES.md.
            # TOMBSTONE: MOJOLEARN_RF_HIST_COLUMNS4 (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
            # Restore: git apply experiments/removed/MOJOLEARN_RF_HIST_COLUMNS4.patch; record in docs/TOMBSTONES.md.
            # TOMBSTONE: MOJOLEARN_RF_HIST_COLUMNS2 (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
            # Restore: git apply experiments/removed/MOJOLEARN_RF_HIST_COLUMNS2.patch; record in docs/TOMBSTONES.md.
            # TOMBSTONE: MOJOLEARN_RF_HIST_COLUMNS8 (force-on knob; the arm is the FAST Apple default) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
            # Restore: git apply experiments/removed/MOJOLEARN_RF_HIST_COLUMNS8.patch; record in docs/TOMBSTONES.md.
            # TOMBSTONE: MOJOLEARN_RF_HIST_COLUMNS8_OFF (old path; EXP:120 KEPT on Apple M3 only, the NVIDIA/AMD A/B is owed) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
            # Restore: git apply experiments/removed/MOJOLEARN_RF_HIST_COLUMNS8_OFF.patch; record in docs/TOMBSTONES.md.
            # TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path switch; EXP:2438 DELETED) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
            # Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-38-trees.patch; record in docs/TOMBSTONES.md.
            comptime USE4 = (
                TARGET_HAS_NVIDIA_GPU
                or TARGET_HAS_APPLE_GPU
                # fam-forests (2026-10-04), IDENTICAL on AMD: the
                # four-column tile there too (integer / fixed-point
                # bins added by atomics, so the same histogram cells
                # as the one-column route: no bit moves). `-D
                # MOJOLEARN_IDN_RF_HIST_COLUMNS4_AMD_OFF` restores the
                # one-column route on AMD.
                or (
                    TARGET_HAS_AMD_GPU
                    and BUILD_MODE == NUMERIC_IDENTICAL
                    and not is_defined[
                        "MOJOLEARN_IDN_RF_HIST_COLUMNS4_AMD_OFF"
                    ]()
                )
                # lane fast-trees: fast AMD default (fast_pass_switches.mojo); False in identical
                or FAST_RF_HIST_COLUMNS4_AMD
            )
            comptime TILE = (10 if is_defined[
                "MOJOLEARN_RF_HIST_COLUMNS10"
            ]() else (
                # FAST Apple default (M3 aft-ab-rfc8: taxi 11.51 -> 11.36 s,
                # Istella 14.38 -> 14.24 s, same hashes as 4-column tiles)
                8 if (
                    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
                    and TARGET_HAS_APPLE_GPU
                ) else 4
            ))
            comptime ENABLED = USE4
            comptime COPIES = 1
            comptime if ENABLED and SMEM_COPIES == 1 and sabotage == 0:
                # Actual bin bytes bound the four-column replicated footprint.
                # Above16KiB the original single-column replica/fallback path runs.
                var need = COPIES * TILE * max_n_bins * num_outputs * size_of[O.BinT]()
                comptime for BYTES in [2048, 4096, 8192, 16384]:
                    comptime SLOTS = BYTES // size_of[O.BinT]()
                    if num_outputs > 0 and need > 0 and need <= SLOTS * size_of[O.BinT]():
                        comptime tiled = build_histograms_binned_columns_kernel[O, TPB, TILE, SLOTS, sampled_labels, 0, COPIES]
                        log_launch_ctx(ctx, "histogram_binned_columns" + String(TILE) + "_" + String(BYTES))
                        ctx.enqueue_function[tiled](
                            argsp.unsafe_origin_cast[MutAnyOrigin](),
                            histograms.unsafe_origin_cast[MutAnyOrigin](),
                            Int32(max_n_bins),
                            work_items.unsafe_origin_cast[MutAnyOrigin](),
                            Int32(col_start),
                            column_samples.unsafe_origin_cast[MutAnyOrigin](),
                            workload_info.unsafe_origin_cast[MutAnyOrigin](),
                            Int32(histogram_grid_y),
                            Int32(small_rows),
                            grid_dim=(histogram_grid_x, (histogram_grid_y + TILE - 1) // TILE),
                            block_dim=TPB,
                        )
                        return
            # DEVIATION 314, shared arm. Uses the default 103a blob; the
            # tier question below is orthogonal and pending its own A/B.
            # DEVIATION 2012 rides only here -- the one arm the flag
            # names (binned + shared); every other instantiation keeps
            # the parameter's default 1.
            comptime ksb = build_histograms_kernel[
                O,
                TPB,
                SMEM_BIN_SLOTS,
                False,
                sabotage,
                True,
                sampled_labels,
                SMEM_COPIES,
            ]
            log_launch_ctx(ctx, "histogram_binned")
            ctx.enqueue_function[ksb](
                argsp.unsafe_origin_cast[MutAnyOrigin](),
                histograms.unsafe_origin_cast[MutAnyOrigin](),
                Int32(max_n_bins),
                work_items.unsafe_origin_cast[MutAnyOrigin](),
                Int32(col_start),
                column_samples.unsafe_origin_cast[MutAnyOrigin](),
                workload_info.unsafe_origin_cast[MutAnyOrigin](),
                Int32(small_rows),
                grid_dim=(histogram_grid_x, histogram_grid_y),
                block_dim=TPB,
            )
            return
        # DEVIATION 103a, TIER MACHINERY (2026-08-22, VERDICT PENDING).
        # Their launcher passes EXACTLY `histogram_dynamic_smem_size` as
        # dynamic shared memory (`builder.cuh:412`, computed at
        # `:526-533`, "stays small enough for good occupancy"); 103a
        # reserves the full 16 KiB tunable limit instead because
        # `stack_allocation` is comptime-static. The launch-log
        # attribution measured this kernel at 85.3% of all device time at
        # the 500k benchmark shape while needing ~2.6 KiB of the 16 KiB
        # reserved, so the dispatch below can launch a tier-sized blob --
        # the smallest byte tier holding `histogram_dynamic_smem_size`
        # (which already includes the copied quantiles and their `:531`
        # alignment padding). Same kernel body, same bytes TOUCHED,
        # bit-identical output (fingerprint gate held through the tiered
        # build); only the RESERVATION changes. The tier taken is visible
        # in the launch log by name.
        # THE TIER MACHINERY SHIPS DISABLED, and the disable is a
        # comptime flag rather than a sentinel: the first shipped form
        # ("tier list [1], nothing fits") was BROKEN BY DESIGN --
        # builder_kernels_check passes `SharedMemoryConfig(use_global, 0)`
        # as a don't-care, 0 <= 1 selected the tier, and
        # `TIER_BYTES // size_of[BinT]` allocated a ZERO-SLOT shared
        # blob: the shared arm accumulated into nothing and every
        # non-zero cell read back 0 (caught by that check, 2026-08-22).
        # Rule 11 needs a measured win to enable the tiers, and the only
        # A/B so far was VOIDed at canary spread 10.5x (a peer GBM
        # benchmark held the GPU); the informal reads suggesting the
        # SMALLER blob is SLOWER on M4 are equally uncertifiable.
        # `build/rf_bench_smem4k` / `_smem16k` are the A/B pair; rerun
        # the gated ABAB on a quiet box before flipping this flag.
        comptime HISTOGRAM_SMEM_TIERS_ENABLED = False
        var launched = False
        comptime if HISTOGRAM_SMEM_TIERS_ENABLED:
            var need_bytes = smem_config.histogram_dynamic_smem_size
            comptime for TIER_BYTES in [2048, 4096, 8192]:
                comptime TIER_SLOTS = TIER_BYTES // size_of[O.BinT]()
                comptime assert TIER_SLOTS > 0, "tier below one BinT slot"
                # `need_bytes > 0` guards the check-suite's don't-care
                # config; a zero size means "not computed", never "fits".
                if not launched and need_bytes > 0 and need_bytes <= TIER_BYTES:
                    # LATENT-DEFECT REPAIR (2026-09-01, disabled path, no
                    # deviation number): this instantiation dropped
                    # `USE_BINNED`, so a binned dataset reaching a tier
                    # would silently run the SEARCHING kernel -- same
                    # bins, but the 4-byte gather + binary search
                    # DEVIATION 314 exists to remove. Unreachable today
                    # twice over (the binned shared arm returns above,
                    # and `HISTOGRAM_SMEM_TIERS_ENABLED` is False); the
                    # dispatch below makes the kernel selection correct
                    # if either guard is ever lifted.
                    if dataset.has_bins:
                        comptime ktb = build_histograms_kernel[
                            O,
                            TPB,
                            TIER_SLOTS,
                            False,
                            sabotage,
                            True,
                            sampled_labels,
                        ]
                        log_launch(
                            "histogram_binned_shared_" + String(TIER_BYTES)
                        )
                        ctx.enqueue_function[ktb](
                            argsp.unsafe_origin_cast[MutAnyOrigin](),
                            histograms.unsafe_origin_cast[MutAnyOrigin](),
                            Int32(max_n_bins),
                            work_items.unsafe_origin_cast[MutAnyOrigin](),
                            Int32(col_start),
                            column_samples.unsafe_origin_cast[
                                MutAnyOrigin
                            ](),
                            workload_info.unsafe_origin_cast[
                                MutAnyOrigin
                            ](),
                            Int32(small_rows),
                            grid_dim=(histogram_grid_x, histogram_grid_y),
                            block_dim=TPB,
                        )
                    else:
                        comptime kt = build_histograms_kernel[
                            O,
                            TPB,
                            TIER_SLOTS,
                            False,
                            sabotage,
                            False,
                            sampled_labels,
                        ]
                        log_launch_ctx(ctx, "histogram_shared_" + String(TIER_BYTES))
                        ctx.enqueue_function[kt](
                            argsp.unsafe_origin_cast[MutAnyOrigin](),
                            histograms.unsafe_origin_cast[MutAnyOrigin](),
                            Int32(max_n_bins),
                            work_items.unsafe_origin_cast[MutAnyOrigin](),
                            Int32(col_start),
                            column_samples.unsafe_origin_cast[
                                MutAnyOrigin
                            ](),
                            workload_info.unsafe_origin_cast[
                                MutAnyOrigin
                            ](),
                            Int32(small_rows),
                            grid_dim=(histogram_grid_x, histogram_grid_y),
                            block_dim=TPB,
                        )
                    launched = True
        if not launched:
            # Above 8 KiB the full 103a blob remains; anything past
            # 16 KiB never reaches this arm because
            # `compute_shared_memory_config` already chose global.
            comptime ks = build_histograms_kernel[
                O, TPB, SMEM_BIN_SLOTS, False, sabotage, False, sampled_labels
            ]
            log_launch_ctx(ctx, "histogram_shared")
            ctx.enqueue_function[ks](
                argsp.unsafe_origin_cast[MutAnyOrigin](),
                histograms.unsafe_origin_cast[MutAnyOrigin](),
                Int32(max_n_bins),
                work_items.unsafe_origin_cast[MutAnyOrigin](),
                Int32(col_start),
                column_samples.unsafe_origin_cast[MutAnyOrigin](),
                workload_info.unsafe_origin_cast[MutAnyOrigin](),
                Int32(small_rows),
                grid_dim=(histogram_grid_x, histogram_grid_y),
                block_dim=TPB,
            )


@fieldwise_init
struct FindBestSplitsArgs[O: ObjectiveLike](Copyable, Movable):
    """DEVIATION 128a's blob for `findBestSplitsKernel`'s three by-value
    arguments: `dataset` (`:356`), `quantiles` (`:357`) and `objective`
    (`:362`)."""

    var dataset: DatasetView[Self.O.DataT, Self.O.LabelT]
    var quantiles: Quantiles[Self.O.DataT]
    var objective: Self.O


def find_best_splits_kernel[
    O: ObjectiveLike,
    TPB: Int,
    sabotage: Int = 0,
    pinned_reduce: Bool = SPLIT_REDUCE_PINNED_DEFAULT,
    zero_after: Bool = False,
    candidates: Bool = False,
](
    argsp: MutPointer[FindBestSplitsArgs[O], MutAnyOrigin],
    histograms: MutPointer[O.BinT, MutAnyOrigin],
    max_n_bins: Int32,
    col_start: Int32,
    column_samples: MutPointer[Int32, MutAnyOrigin],
    mutex: MutPointer[Int32, MutAnyOrigin],
    splits: MutPointer[Split[O.DataT], MutAnyOrigin],
    cand: MutPointer[Split[O.DataT], MutAnyOrigin],
    work_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    small_rows: Int32,
):
    """`findBestSplitsKernel`, `:353-393`.

    Grid is 2D: `blockIdx.x` is the node in the batch, `blockIdx.y` the
    column within this sampling round -- so `splits + nid` and
    `mutex + nid` are contended by all `gridDim.y` column blocks of one
    node, which is what `Split::evalBestSplit`'s mutex is for.

    THE HISTOGRAM READ HERE IS ALWAYS GLOBAL. `buildHistogramsKernel`
    flushes its shared copy out at `:346-351`, so both of its arms leave
    the same bytes in `histograms` and this kernel has one arm.

    `sabotage` is a CHECK HOOK and 0 is the only value a caller may pass;
    1 sums `global_sample_count` over class 0 alone (`:374-378`), which
    leaves a one-class problem bit-identical and makes every
    multi-class `nRight = len - nLeft` wrong. 2 is forwarded to
    `core/block_scan.pdf_to_cdf` as ITS sabotage 2, which drops the chunk
    carry so that only the first `TPB` bins of each class come out right
    -- invisible whenever `n_bins <= TPB`, which is why the check runs
    this arm at `TPB = 32` with `n_bins = 100`.
    """
    # `:364-367` -- their `__shared__ __align__(alignof(Split)) unsigned
    # char split_scratch_storage[sizeof(Split) * n_split_warps]` and the
    # `reinterpret_cast`. A non-trivially-constructible type cannot be
    # `__shared__` in CUDA either, which is why theirs is a byte array;
    # `Split` is `TrivialRegisterPassable` here, so the allocation is
    # typed and the cast has nothing to do. `raft::WarpSize` is their
    # hardcoded 32; `WARP_SIZE` is queried (DEVIATION 104 in split.mojo).
    # DEVIATION 404: the pinned arm spells the shuffle through shared
    # memory, so its scratch is one slot per THREAD rather than per warp;
    # its lane count must divide the block.
    comptime assert (not pinned_reduce) or (
        TPB % PINNED_SPLIT_REDUCE_LANES == 0
    ), "pinned split reduce needs TPB % 32 == 0 (DEVIATION 404)"
    comptime N_SPLIT_SCRATCH = TPB if pinned_reduce else ceildiv(
        TPB, WARP_SIZE
    )
    var split_scratch = stack_allocation[
        N_SPLIT_SCRATCH,
        Split[O.DataT],
        address_space = AddressSpace.SHARED,
    ]()

    # DEVIATION 1893: this kernel reads ONE dataset field
    # (`n_sampled_cols`, the `column_samples` stride at `:373`) and two
    # quantile members, so those load individually and only the
    # objective -- whose fields feed `Gain` -- stays a register copy.
    # The whole-blob `.copy()` this replaces pinned ~130 bytes per
    # thread for three loads' worth of use.
    ref args = argsp[unsafe_offset=0]
    var objective = args.objective.copy()

    # `:369`
    var nid = Int32(Int(block_idx.x))

    # `:371-374`
    var col_index = col_start + Int32(Int(block_idx.y))
    var col = column_samples[
        unsafe_offset = Int(nid) * Int(args.dataset.n_sampled_cols)
        + Int(col_index)
    ]
    var n_bins = args.quantiles.n_bins_array[unsafe_offset = Int(col)]

    # `:376-380`
    var n_classes = objective.NumClasses()
    var histograms_offset = (
        (Int(nid) * Int(grid_dim.y) + Int(block_idx.y))
        * Int(max_n_bins)
        * Int(n_classes)
    )
    var histogram = histograms.unsafe_offset(histograms_offset)
    var quantiles_for_split = args.quantiles.quantiles_array.unsafe_offset(
        Int(max_n_bins) * Int(col)
    )

    # `:382-387`:
    #
    #     std::int64_t global_sample_count = 0;
    #     for (IdxT c = 0; c < n_classes; ++c) {
    #       global_sample_count += static_cast<std::int64_t>(
    #         pdf_to_cdf<BinT, IdxT, TPB>(histogram + n_bins * c, n_bins).Count());
    #     }
    #
    # EVERY thread of the block must reach every `pdf_to_cdf` -- it
    # contains barriers -- so the loop bound is uniform and the call is
    # unconditional. `ScanBin` is DEVIATION 129b.
    var scan_histogram = histogram.unsafe_bitcast[ScanBin[O.BinT]]()
    var global_sample_count = Int64(0)
    # DEVIATION 2502: the largest single-class count, for the pure-node
    # mark after the merge. Every column's histogram sums to the node's
    # class totals, so any column block may compute it.
    var max_class_count = Int64(0)
    # Best-first growth on a weighted fit (ensemble/best_first.mojo, THE SIZE): the node's weight units, the
    # planes' last cumulative bins summed. A comptime arm: nothing on a count objective.
    var node_units = Int64(0)
    comptime class_limit_all = sabotage != 1
    comptime cdf_sab = 2 if sabotage == 2 else 0
    for c in range(Int(n_classes)):
        var total = pdf_to_cdf[
            ScanBin[O.BinT],
            TPB,
            address_space = AddressSpace.GENERIC,
            sabotage=cdf_sab,
        ](scan_histogram.unsafe_offset(Int(n_bins) * c), n_bins)
        var class_count = Int64(Int(total.b.Count()))
        comptime if O.BinT.weighted:
            node_units += Int64(Int(total.b.WeightUnits()))
        if class_count > max_class_count:
            max_class_count = class_count
        comptime if class_limit_all:
            global_sample_count += class_count
        else:
            # SABOTAGE: only class 0 reaches the total.
            if c == 0:
                global_sample_count += class_count

    # `:389`
    barrier()

    # `:391`
    var sp = objective.Gain(
        histogram, quantiles_for_split, col, global_sample_count, n_bins
    )
    # DEVIATION 2502: every thread's candidate carries the node's purity,
    # so whichever candidate the block publishes writes the same flag.
    var node_pure = (
        n_classes > Int32(1)
        and global_sample_count > Int64(0)
        and max_class_count == global_sample_count
        and objective.PureNodeIsTerminal()
    )
    sp.pure = Int32(1) if node_pure else Int32(0)
    comptime if O.BinT.weighted:
        sp.node_units = node_units

    # `:393`
    barrier()

    # `:395` -- `sp.evalBestSplit(split_scratch, splits + nid, mutex + nid,
    # quantiles_for_split, n_bins);` DEVIATION 404 picks the arm: the
    # pinned reduction under NUMERIC_IDENTICAL (width 32 on every vendor,
    # no warp primitives), the reference warp-shuffle reduction under
    # FAST. At `WARP_SIZE == 32` the two arms are the same function --
    # `builder_kernels_check.mojo`'s arm C-pinned holds that per cell.
    comptime if candidates and pinned_reduce:
        # DEVIATION 5611: the pinned reduction, then this block's own
        # slot; no mutex, no payload crossing threadgroups in-kernel.
        sp.eval_best_split_pinned_to_candidate(
            split_scratch,
            cand.unsafe_offset(
                Int(nid) * Int(grid_dim.y) + Int(block_idx.y)
            ),
            quantiles_for_split,
            n_bins,
        )
    elif candidates:
        # HIST_SPLIT_CANDIDATES_DEFAULT: this block's own slot, no mutex.
        sp.eval_best_split_to_candidate(
            split_scratch,
            cand.unsafe_offset(
                Int(nid) * Int(grid_dim.y) + Int(block_idx.y)
            ),
            quantiles_for_split,
            n_bins,
        )
    elif pinned_reduce:
        sp.eval_best_split_pinned(
            split_scratch,
            splits.unsafe_offset(Int(nid)),
            mutex.unsafe_offset(Int(nid)),
            quantiles_for_split,
            n_bins,
        )
    else:
        sp.eval_best_split(
            split_scratch,
            splits.unsafe_offset(Int(nid)),
            mutex.unsafe_offset(Int(nid)),
            quantiles_for_split,
            n_bins,
        )

    # DEVIATION 2502: the node's purity goes to the slot's own field. A
    # merge above writes the same value (`_publish_to_global`), so the
    # order of this store and any merge does not matter; a node no block
    # published keeps initSplit's 0 until this store. The host reads it
    # as `terminal` and leaves the node out regardless of `colid`
    # (`_read_splits_host`). Regression has one plane and is never marked.
    if Int(block_idx.y) == 0 and Int(thread_idx.x) == 0:
        # A word store through the field's own pointer: a struct-level
        # read-modify-write here could race a concurrent publish.
        Split[O.DataT].pure_flag_ptr(splits.unsafe_offset(Int(nid)))[
            unsafe_offset=0
        ] = sp.pure

    # HIST_ZERO_AFTER_READ_DEFAULT: hand the block's cells back zeroed. Every
    # read of them (the scans, `Gain`, the split reduce) is behind the
    # barrier; nothing after this kernel reads them before the next
    # round's histogram accumulates into them.
    comptime if zero_after:
        # WHY `barrier()` IS ENOUGH HERE, ON APPLE TOO (whose `barrier()`
        # orders threadgroup memory only; an `air.wg.barrier(3, 1)` call
        # conflicts with the stdlib's declaration in this module). The zero
        # is a WRITE after READS, never a read of another thread's store:
        # every thread's loads of these cells fed the split it computed and
        # the reduce before this point, so each load had returned before its
        # thread arrived here. The only earlier STORES to these cells are
        # `pdf_to_cdf`'s in-place cdf writes:
        # class `c`'s cell `c * n_bins + tix` is written there by thread
        # `tix mod TPB`, and the loop below gives each cell to that SAME
        # thread (program order), per class.
        barrier()
        for c in range(Int(n_classes)):
            var z = Int(thread_idx.x)
            while z < Int(n_bins):
                histogram[unsafe_offset = c * Int(n_bins) + z] = O.BinT()
                z += TPB


# (Sweep 2026-11-15: small_node_split_kernel, launched only under the folded T05 / the deleted
# RF_SMALL_NODE_FUSED, removed.)


# TOMBSTONE: MOJOLEARN_RF_FBS_WARP_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_RF_FBS_WARP_OFF.patch; record in docs/TOMBSTONES.md.
comptime FBS_WARP_DEFAULT = (
    BUILD_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU
) or FAST_RF_FBS_WARP  # fast NVIDIA/AMD default (fast_pass_switches.mojo); False in identical
"""FAST on Apple: `find_best_splits` gives each (node, column) ONE SIMD
group instead of a 128-thread block (`find_best_splits_warp_kernel`). The
cumulative histogram is built in threadgroup memory (per-lane chunk sums,
then each lane adds the chunks before it: integer / fixed-point bins, so
the same cells in any order), the gain scan is `GainStrided` over the
lane's bins, and lane 0 publishes through the same `_publish_to_global`.
At depth a level holds hundreds of thousands of (node, column) cells, each
of which paid a 128-thread block and a barrier-bound scan."""

# TOMBSTONE: MOJOLEARN_AFT_F03 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_AFT_F03.patch; record in docs/TOMBSTONES.md.
comptime FBS_WARP_CELLS = 4


def find_best_splits_warp_kernel[
    O: ObjectiveLike,
    SLOTS: Int,
    zero_after: Bool,
    candidates: Bool = False,
](
    argsp: MutPointer[FindBestSplitsArgs[O], MutAnyOrigin],
    histograms: MutPointer[O.BinT, MutAnyOrigin],
    max_n_bins: Int32,
    col_start: Int32,
    column_samples: MutPointer[Int32, MutAnyOrigin],
    mutex: MutPointer[Int32, MutAnyOrigin],
    splits: MutPointer[Split[O.DataT], MutAnyOrigin],
    cand: MutPointer[Split[O.DataT], MutAnyOrigin],
    n_cells_y: Int32,
):
    """`find_best_splits_kernel` (non-candidate, warp-shuffle arm) with
    `FBS_WARP_CELLS` (node, column) cells per block, one per SIMD group.
    Grid `(n_nodes, ceil(n_cells_y / FBS_WARP_CELLS))`; the global
    histogram layout is unchanged (`(nid * n_cells_y + y)` cells)."""
    ref args = argsp[unsafe_offset=0]
    var objective = args.objective.copy()
    var nid = Int(block_idx.x)
    var warp = Int(thread_idx.x) // WARP_SIZE
    var lane = Int(lane_id())
    var y = Int(block_idx.y) * FBS_WARP_CELLS + warp
    var active = y < Int(n_cells_y)
    var n_classes = Int(objective.NumClasses())
    var s_hist = stack_allocation[
        FBS_WARP_CELLS * SLOTS, O.BinT, address_space=AddressSpace.SHARED
    ]()
    var s_tot = stack_allocation[
        FBS_WARP_CELLS * WARP_SIZE, O.BinT, address_space=AddressSpace.SHARED
    ]()
    var mine = s_hist.unsafe_offset(warp * SLOTS)
    var tots = s_tot.unsafe_offset(warp * WARP_SIZE)
    var col = Int32(0)
    var n_bins = Int32(0)
    if active:
        col = column_samples[
            unsafe_offset = nid * Int(args.dataset.n_sampled_cols)
            + Int(col_start)
            + y
        ]
        n_bins = args.quantiles.n_bins_array[unsafe_offset = Int(col)]
    var nb = Int(n_bins)
    var per = (nb + WARP_SIZE - 1) // WARP_SIZE
    var hist = histograms.unsafe_offset(
        (nid * Int(n_cells_y) + y) * Int(max_n_bins) * n_classes
    )
    var b0 = lane * per
    for c in range(n_classes):
        if active:
            var acc = O.BinT()
            for j in range(per):
                var b = b0 + j
                if b < nb:
                    acc = acc + hist[unsafe_offset = c * nb + b]
                    mine[unsafe_offset = c * nb + b] = acc
            tots[unsafe_offset=lane] = acc
        barrier()
        if active:
            var pre = O.BinT()
            for l in range(lane):
                pre = pre + tots[unsafe_offset=l]
            for j in range(per):
                var b = b0 + j
                if b < nb:
                    mine[unsafe_offset = c * nb + b] = (
                        mine[unsafe_offset = c * nb + b] + pre
                    )
        barrier()
    var sp = Split[O.DataT]()
    var quantiles_for_split = args.quantiles.quantiles_array.unsafe_offset(
        Int(max_n_bins) * Int(col)
    )
    if active:
        var global_sample_count = Int64(0)
        var max_class_count = Int64(0)
        # best-first's weighted node size (`Split.node_units`), as the block kernel sums it
        var node_units = Int64(0)
        for c in range(n_classes):
            var cc = Int64(Int(mine[unsafe_offset = c * nb + nb - 1].Count()))
            comptime if O.BinT.weighted:
                node_units += Int64(Int(mine[unsafe_offset = c * nb + nb - 1].WeightUnits()))
            if cc > max_class_count:
                max_class_count = cc
            global_sample_count += cc
        sp = objective.GainStrided(
            mine,
            quantiles_for_split,
            col,
            global_sample_count,
            n_bins,
            Int32(lane),
            Int32(WARP_SIZE),
        )
        var node_pure = (
            n_classes > 1
            and global_sample_count > Int64(0)
            and max_class_count == global_sample_count
            and objective.PureNodeIsTerminal()
        )
        sp.pure = Int32(1) if node_pure else Int32(0)
        comptime if O.BinT.weighted:
            sp.node_units = node_units
    sp.warp_reduce()
    if active and lane == 0:
        comptime if candidates:
            var slot = cand.unsafe_offset(nid * Int(n_cells_y) + y)
            if sp.IsValid():
                sp.select_split_range_midpoint(quantiles_for_split, n_bins)
                slot[unsafe_offset=0] = sp.copy()
            else:
                slot[unsafe_offset=0] = Split[O.DataT]()
        else:
            if sp.IsValid():
                sp._publish_to_global(
                    splits.unsafe_offset(nid),
                    mutex.unsafe_offset(nid),
                    quantiles_for_split,
                    n_bins,
                )
        if y == 0:
            Split[O.DataT].pure_flag_ptr(splits.unsafe_offset(nid))[
                unsafe_offset=0
            ] = sp.pure
    comptime if zero_after:
        if active:
            var z = lane
            var cells = nb * n_classes
            while z < cells:
                hist[unsafe_offset=z] = O.BinT()
                z += WARP_SIZE


def launch_find_best_splits_kernel[
    O: ObjectiveLike,
    TPB: Int = TPB_DEFAULT,
    sabotage: Int = 0,
    pinned_reduce: Bool = SPLIT_REDUCE_PINNED_DEFAULT,
    zero_after: Bool = False,
    candidates: Bool = False,
](
    ctx: DeviceContext,
    histograms: MutPointer[O.BinT, MutUntrackedOrigin],
    max_n_bins: Int,
    col_start: Int,
    column_samples: MutPointer[Int32, MutUntrackedOrigin],
    mutex: MutPointer[Int32, MutUntrackedOrigin],
    splits: MutPointer[Split[O.DataT], MutUntrackedOrigin],
    split_grid_x: Int,
    split_grid_y: Int,
    argsp: MutPointer[FindBestSplitsArgs[O], MutUntrackedOrigin],
    cand: MutPointer[Split[O.DataT], MutUntrackedOrigin],
    num_outputs: Int = 0,
    small_rows: Int = 0,
    work_items: Optional[MutPointer[NodeWorkItem, MutUntrackedOrigin]] = None,
) raises:
    """`launchFindBestSplitsKernel`, `:423-445`.

    `small_rows` is unread since the T05 sweep (2026-11-15); kept in the
    kernel ABI that ensemble/checks launches directly.

    DEVIATION 1893: `argsp` is the caller's already-uploaded
    `FindBestSplitsArgs` blob (dataset + quantiles + objective), staged
    once per sampling round in `builder.mojo`.
    """
    if split_grid_x <= 0 or split_grid_y <= 0:
        return
    comptime if FBS_WARP_DEFAULT and not pinned_reduce and sabotage == 0:
        if num_outputs > 0:
            var need = max_n_bins * num_outputs * size_of[O.BinT]()
            comptime for BYTES in [1024, 2048, 4096]:
                comptime SLOTS = BYTES // size_of[O.BinT]()
                if need <= BYTES:
                    comptime kw = find_best_splits_warp_kernel[
                        O, SLOTS, zero_after, candidates
                    ]
                    log_launch_ctx(ctx, "find_best_splits_warp")
                    ctx.enqueue_function[kw](
                        argsp.unsafe_origin_cast[MutAnyOrigin](),
                        histograms.unsafe_origin_cast[MutAnyOrigin](),
                        Int32(max_n_bins),
                        Int32(col_start),
                        column_samples.unsafe_origin_cast[MutAnyOrigin](),
                        mutex.unsafe_origin_cast[MutAnyOrigin](),
                        splits.unsafe_origin_cast[MutAnyOrigin](),
                        (cand if candidates else splits).unsafe_origin_cast[MutAnyOrigin](),
                        Int32(split_grid_y),
                        grid_dim=(
                            split_grid_x,
                            ceildiv(split_grid_y, FBS_WARP_CELLS),
                        ),
                        block_dim=FBS_WARP_CELLS * WARP_SIZE,
                    )
                    return
    comptime k = find_best_splits_kernel[
        O, TPB, sabotage, pinned_reduce, zero_after, candidates
    ]
    if small_rows > 0 and not work_items:
        raise Error("launch_find_best_splits_kernel: small_rows needs work_items")
    # With small_rows == 0 the kernel never reads `work_items`; any valid
    # pointer is passed so the signature stays one kernel.
    var wi = (
        work_items.value() if work_items else splits.unsafe_bitcast[NodeWorkItem]()
    )
    log_launch_ctx(ctx, "find_best_splits")
    ctx.enqueue_function[k](
        argsp.unsafe_origin_cast[MutAnyOrigin](),
        histograms.unsafe_origin_cast[MutAnyOrigin](),
        Int32(max_n_bins),
        Int32(col_start),
        column_samples.unsafe_origin_cast[MutAnyOrigin](),
        mutex.unsafe_origin_cast[MutAnyOrigin](),
        splits.unsafe_origin_cast[MutAnyOrigin](),
        (cand if candidates else splits).unsafe_origin_cast[MutAnyOrigin](),
        wi.unsafe_origin_cast[MutAnyOrigin](),
        Int32(small_rows),
        grid_dim=(split_grid_x, split_grid_y),
        block_dim=TPB,
    )



def merge_split_candidates_kernel[
    dtype: DType
](
    splits: MutPointer[Split[dtype], MutAnyOrigin],
    cand: MutPointer[Split[dtype], MutAnyOrigin],
    n_nodes: Int32,
    n_cand: Int32,
):
    """HIST_SPLIT_CANDIDATES_DEFAULT's fold: one thread per node merges its
    `n_cand` column blocks' candidates into `splits[nid]` with `update`
    (their total order) and carries `pure` exactly as `_publish_to_global`
    does on a successful update."""
    var nid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if nid >= Int(n_nodes):
        return
    var reg = splits[unsafe_offset=nid].copy()
    var changed = False
    for y in range(Int(n_cand)):
        var c = cand[unsafe_offset = nid * Int(n_cand) + y].copy()
        if not c.IsValid():
            continue
        if reg.update(
            c.quesval,
            c.colid,
            c.best_metric_val,
            c.global_nLeft,
            c.split_start,
            c.split_end,
        ):
            reg.pure = c.pure
            reg.node_units = c.node_units
            changed = True
    if changed:
        splits[unsafe_offset=nid] = reg.copy()


# ===========================================================================
# MONOTONIC CONSTRAINTS (lane w652, scikit-learn's `monotonic_cst`): the constrained builder's three kernels.
# SEPARATE KERNELS, selected once per fit by `Builder[..., MONO=True]` (builder.mojo `_compute_split`,
# `set_leaf_predictions`): `find_best_splits_kernel`, `merge_split_candidates_kernel` and `leaf_kernel` above are not
# touched, so a fit without the constraint launches the very kernels it launched before. The constraint's arithmetic
# is ensemble/monotonic_cst.mojo's one body (the host column, ensemble/host/rf_oracle.mojo, calls the same).
# ===========================================================================


def find_best_splits_mono_kernel[
    O: ObjectiveLike,
    TPB: Int,
    pinned_reduce: Bool = SPLIT_REDUCE_PINNED_DEFAULT,
    zero_after: Bool = False,
](
    argsp: MutPointer[FindBestSplitsArgs[O], MutAnyOrigin],
    histograms: MutPointer[O.BinT, MutAnyOrigin],
    max_n_bins: Int32,
    col_start: Int32,
    column_samples: MutPointer[Int32, MutAnyOrigin],
    splits: MutPointer[Split[O.DataT], MutAnyOrigin],
    cand: MutPointer[Split[O.DataT], MutAnyOrigin],
    cand_vals: MutPointer[Float32, MutAnyOrigin],
    mono_cst: MutPointer[Int32, MutAnyOrigin],
    mono_bounds: MutPointer[Float32, MutAnyOrigin],
):
    """`find_best_splits_kernel` in its CANDIDATES form (one slot per (node, column) block, folded after the kernel by
    `merge_split_candidates_mono_kernel`) for a fit with monotonic constraints. The same scans, the same purity word,
    the same reduction and the same hand-back of the cells; two differences:

    - a column whose constraint `mono_cst[col]` is +1 / -1 searches with `GainStridedMono` (every candidate `Gain`
      admits, rejected when its children break the constraint or leave the node's bounds `mono_bounds[2 nid ..]`,
      scikit-learn's `_splitter.pyx:426-436`); a free column searches with `Gain`, as the unconstrained kernel does
      (scikit-learn tests no bound on a free feature's split). The branch is per block (one column a block), never
      inside the bin loop;
    - thread 0, which holds the block's winner after the reduction, writes the winner's children values
      (`MonoChildValues` at its bin, the same values on every bin of its equivalent range: one left partition) to
      `cand_vals[2 slot ..]`, which the fold carries to the node: the middle value of its children's bounds
      (builder.mojo `_mono_push`). An invalid winner writes zeros (never read: the node does not split).

    The constrained fit forces the candidates form on every build (the mutex publish of `eval_best_split` has no
    slot to carry the values), so `splits` is written only through the purity word, as the candidates arm of
    `find_best_splits_kernel` writes it."""
    comptime assert (not pinned_reduce) or (
        TPB % PINNED_SPLIT_REDUCE_LANES == 0
    ), "pinned split reduce needs TPB % 32 == 0 (DEVIATION 404)"
    comptime N_SPLIT_SCRATCH = TPB if pinned_reduce else ceildiv(
        TPB, WARP_SIZE
    )
    var split_scratch = stack_allocation[
        N_SPLIT_SCRATCH,
        Split[O.DataT],
        address_space = AddressSpace.SHARED,
    ]()
    ref args = argsp[unsafe_offset=0]
    var objective = args.objective.copy()
    var nid = Int32(Int(block_idx.x))
    var col_index = col_start + Int32(Int(block_idx.y))
    var col = column_samples[
        unsafe_offset = Int(nid) * Int(args.dataset.n_sampled_cols)
        + Int(col_index)
    ]
    var n_bins = args.quantiles.n_bins_array[unsafe_offset = Int(col)]
    var n_classes = objective.NumClasses()
    var slot = Int(nid) * Int(grid_dim.y) + Int(block_idx.y)
    var histogram = histograms.unsafe_offset(
        slot * Int(max_n_bins) * Int(n_classes)
    )
    var quantiles_for_split = args.quantiles.quantiles_array.unsafe_offset(
        Int(max_n_bins) * Int(col)
    )
    # the scans of `find_best_splits_kernel` (every thread reaches every `pdf_to_cdf`: it holds barriers)
    var scan_histogram = histogram.unsafe_bitcast[ScanBin[O.BinT]]()
    var global_sample_count = Int64(0)
    var max_class_count = Int64(0)
    var node_units = Int64(0)
    for c in range(Int(n_classes)):
        var total = pdf_to_cdf[
            ScanBin[O.BinT],
            TPB,
            address_space = AddressSpace.GENERIC,
        ](scan_histogram.unsafe_offset(Int(n_bins) * c), n_bins)
        var class_count = Int64(Int(total.b.Count()))
        comptime if O.BinT.weighted:
            node_units += Int64(Int(total.b.WeightUnits()))
        if class_count > max_class_count:
            max_class_count = class_count
        global_sample_count += class_count
    barrier()
    # the column's constraint and the node's bounds: three loads a block, uniform across its threads
    var cst = mono_cst[unsafe_offset = Int(col)]
    var lower = mono_bounds[unsafe_offset = 2 * Int(nid)]
    var upper = mono_bounds[unsafe_offset = 2 * Int(nid) + 1]
    var sp: Split[O.DataT]
    if cst == Int32(0):
        sp = objective.Gain(
            histogram, quantiles_for_split, col, global_sample_count, n_bins
        )
    else:
        sp = objective.GainStridedMono(
            histogram,
            quantiles_for_split,
            col,
            global_sample_count,
            n_bins,
            Int32(Int(thread_idx.x)),
            Int32(Int(block_dim.x)),
            cst,
            lower,
            upper,
        )
    var node_pure = (
        n_classes > Int32(1)
        and global_sample_count > Int64(0)
        and max_class_count == global_sample_count
        and objective.PureNodeIsTerminal()
    )
    sp.pure = Int32(1) if node_pure else Int32(0)
    comptime if O.BinT.weighted:
        sp.node_units = node_units
    barrier()
    comptime if pinned_reduce:
        sp.eval_best_split_pinned_to_candidate(
            split_scratch, cand.unsafe_offset(slot), quantiles_for_split, n_bins
        )
    else:
        sp.eval_best_split_to_candidate(
            split_scratch, cand.unsafe_offset(slot), quantiles_for_split, n_bins
        )
    # thread 0 holds the block's winner (midpoint applied): its children's values, read from the cumulative cells
    # before they are handed back below
    if Int(thread_idx.x) == 0:
        var values = SIMD[DType.float32, 2](0.0, 0.0)
        if sp.IsValid():
            values = objective.MonoChildValues(histogram, sp.split_start, n_bins)
        cand_vals[unsafe_offset = 2 * slot] = values[0]
        cand_vals[unsafe_offset = 2 * slot + 1] = values[1]
    if Int(block_idx.y) == 0 and Int(thread_idx.x) == 0:
        Split[O.DataT].pure_flag_ptr(splits.unsafe_offset(Int(nid)))[
            unsafe_offset=0
        ] = sp.pure
    comptime if zero_after:
        # `find_best_splits_kernel`'s hand-back (its note: a write after reads, each cell by the thread that scanned it)
        barrier()
        for c in range(Int(n_classes)):
            var z = Int(thread_idx.x)
            while z < Int(n_bins):
                histogram[unsafe_offset = c * Int(n_bins) + z] = O.BinT()
                z += TPB


def launch_find_best_splits_mono_kernel[
    O: ObjectiveLike,
    TPB: Int = TPB_DEFAULT,
    pinned_reduce: Bool = SPLIT_REDUCE_PINNED_DEFAULT,
    zero_after: Bool = False,
](
    ctx: DeviceContext,
    histograms: MutPointer[O.BinT, MutUntrackedOrigin],
    max_n_bins: Int,
    col_start: Int,
    column_samples: MutPointer[Int32, MutUntrackedOrigin],
    splits: MutPointer[Split[O.DataT], MutUntrackedOrigin],
    split_grid_x: Int,
    split_grid_y: Int,
    argsp: MutPointer[FindBestSplitsArgs[O], MutUntrackedOrigin],
    cand: MutPointer[Split[O.DataT], MutUntrackedOrigin],
    cand_vals: MutPointer[Float32, MutUntrackedOrigin],
    mono_cst: MutPointer[Int32, MutUntrackedOrigin],
    mono_bounds: MutPointer[Float32, MutUntrackedOrigin],
) raises:
    """One launch of `find_best_splits_mono_kernel` over (nodes, this chunk's columns), as
    `launch_find_best_splits_kernel` launches its block kernel."""
    if split_grid_x <= 0 or split_grid_y <= 0:
        return
    comptime k = find_best_splits_mono_kernel[O, TPB, pinned_reduce, zero_after]
    log_launch_ctx(ctx, "find_best_splits_mono")
    ctx.enqueue_function[k](
        argsp.unsafe_origin_cast[MutAnyOrigin](),
        histograms.unsafe_origin_cast[MutAnyOrigin](),
        Int32(max_n_bins),
        Int32(col_start),
        column_samples.unsafe_origin_cast[MutAnyOrigin](),
        splits.unsafe_origin_cast[MutAnyOrigin](),
        cand.unsafe_origin_cast[MutAnyOrigin](),
        cand_vals.unsafe_origin_cast[MutAnyOrigin](),
        mono_cst.unsafe_origin_cast[MutAnyOrigin](),
        mono_bounds.unsafe_origin_cast[MutAnyOrigin](),
        grid_dim=(split_grid_x, split_grid_y),
        block_dim=TPB,
    )


def merge_split_candidates_mono_kernel[
    dtype: DType
](
    splits: MutPointer[Split[dtype], MutAnyOrigin],
    cand: MutPointer[Split[dtype], MutAnyOrigin],
    cand_vals: MutPointer[Float32, MutAnyOrigin],
    node_vals: MutPointer[Float32, MutAnyOrigin],
    n_nodes: Int32,
    n_cand: Int32,
):
    """`merge_split_candidates_kernel`'s fold (the same `update` order, the same carried words) that also carries the
    winning candidate's children values into `node_vals[2 nid ..]`: the values of the LAST candidate whose `update`
    took (a replace, or a merge of the same column's equivalent range, whose values are the same), which is the
    node's split after the fold. Across a round's column chunks a node keeps the values of the chunk its split came
    from (a later chunk that does not move the split writes nothing)."""
    var nid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if nid >= Int(n_nodes):
        return
    var reg = splits[unsafe_offset=nid].copy()
    var changed = False
    var value_left = Float32(0)
    var value_right = Float32(0)
    for y in range(Int(n_cand)):
        var at = nid * Int(n_cand) + y
        var c = cand[unsafe_offset=at].copy()
        if not c.IsValid():
            continue
        if reg.update(
            c.quesval,
            c.colid,
            c.best_metric_val,
            c.global_nLeft,
            c.split_start,
            c.split_end,
        ):
            reg.pure = c.pure
            reg.node_units = c.node_units
            value_left = cand_vals[unsafe_offset = 2 * at]
            value_right = cand_vals[unsafe_offset = 2 * at + 1]
            changed = True
    if changed:
        splits[unsafe_offset=nid] = reg.copy()
        node_vals[unsafe_offset = 2 * nid] = value_left
        node_vals[unsafe_offset = 2 * nid + 1] = value_right


def mono_clip_leaves_kernel[
    dtype: DType, CLASSIFIER: Bool
](
    tree: MutPointer[SparseTreeNode[dtype], MutAnyOrigin],
    leaves: MutPointer[Scalar[dtype], MutAnyOrigin],
    bounds: MutPointer[Float32, MutAnyOrigin],
    n_nodes: Int32,
    n_out: Int32,
):
    """scikit-learn's `clip_node_value` on every leaf of a constrained tree, after the leaf pass and before the
    leaves are read: the leaf's value (a classifier's class-0 probability) clipped into the node's bounds
    `bounds[2 i ..]` (ensemble/monotonic_cst.mojo `mono_clip`); a binary classifier's second word then holds its
    UNCLIPPED class-0 probability (lane w707a: tree_'s impurities and ccp_alpha need the class weights), which the
    forest member turns into `1 - p0` right after the export (ensemble/forest_member_run.mojo `_mono_finish`). One
    thread a node; an internal node's zeros are left."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_nodes):
        return
    if not tree[unsafe_offset=i].IsLeaf():
        return
    var at = i * Int(n_out)
    var lower = bounds[unsafe_offset = 2 * i]
    var upper = bounds[unsafe_offset = 2 * i + 1]
    var raw = leaves[unsafe_offset=at].cast[DType.float32]()
    var v0 = mono_clip(raw, lower, upper)
    leaves[unsafe_offset=at] = v0.cast[dtype]()
    comptime if CLASSIFIER:
        leaves[unsafe_offset = at + 1] = raw.cast[dtype]()


# (Sweep 2026-11-15: merge_split_candidates_parallel_kernel, launched only under the folded T07, removed.)
# (Sweep 2026-11-15: clear_live_histogram_bins_kernel, launched only under the folded T04, removed.)


# (Sweep 2026-11-15: publish_histogram_child_counts_kernel, launched only under the folded C48, removed.)


# ===========================================================================
# DEVIATION 314 -- the dataset is binned ONCE per forest.
# ===========================================================================


def bin_dataset_kernel[dtype: DType](
    data: MutPointer[Scalar[dtype], MutAnyOrigin],
    bins: MutPointer[UInt8, MutAnyOrigin],
    quantiles_array: MutPointer[Scalar[dtype], MutAnyOrigin],
    n_bins_array: MutPointer[Int32, MutAnyOrigin],
    max_n_bins: Int32,
    n_rows: Int32,
    n_cols: Int32,
    row_stride: Int64,
    col_stride: Int64,
    bins_row_major: Int32,
):
    """DEVIATION 314. One thread per (row, col): store
    `lower_bound(quantiles[col], value)` as a uint8, at the SAME offset
    formula `value()` uses, so `DatasetView.bin_of` reads what the
    histogram kernel's search (`builder_kernels_impl.cuh:341`) would
    have computed. Grid y is the column, x strides the rows -- the
    quantile row for a column is read once per thread, the data column
    is walked coalesced for the column-major default.

    This kernel has no cuML counterpart: their histogram kernel
    re-searches at every level (`:336-343`). The index it stores is the
    IDENTICAL pure function of (row, col), which is the whole
    bit-identity argument.
    """
    var col = Int32(Int(block_idx.y))
    var n_bins = n_bins_array[unsafe_offset = Int(col)]
    var q = quantiles_array.unsafe_offset(Int(max_n_bins) * Int(col))
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n_rows):
        var off = Int(
            Int64(i) * row_stride + Int64(Int(col)) * col_stride
        )
        var b = lower_bound_aspace(q, n_bins, data[unsafe_offset=off])
        # TOMBSTONE: MOJOLEARN_TREES_T08_LAYOUT (unmeasured knob; layout 1 kept) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
        # Restore: git apply experiments/removed/MOJOLEARN_TREES_T08_LAYOUT.expdel2-38-trees.patch; record in docs/TOMBSTONES.md.
        # TOMBSTONE: MOJOLEARN_TREES_T08_BITS (unmeasured knob; 8 bits kept) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
        # Restore: git apply experiments/removed/MOJOLEARN_TREES_T08_BITS.expdel2-38-trees.patch; record in docs/TOMBSTONES.md.
        # (Sweep 2026-11-15: the folded T08 row-major-bins branch was removed here.)
        if bins_row_major != 0:
            bins[unsafe_offset = i * Int(n_cols) + Int(col)] = UInt8(Int(b))
        else:
            bins[unsafe_offset=off] = UInt8(Int(b))
        i += stride


def launch_bin_dataset[dtype: DType](
    ctx: DeviceContext,
    data: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    mut bins_buf: DeviceBuffer[DType.uint8],
    quantiles_array: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    n_bins_array: MutPointer[Int32, MutUntrackedOrigin],
    max_n_bins: Int,
    n_rows: Int,
    n_cols: Int,
    row_stride: Int,
    col_stride: Int,
    bins_row_major: Bool = False,
) raises:
    """DEVIATION 314's one launch, once per forest, right after
    `compute_quantiles`. The caller guards `max_n_bins <= 256`."""
    if n_rows <= 0 or n_cols <= 0:
        return
    var blocks_x = ceildiv(n_rows, 256)
    log_launch_ctx(ctx, "bin_dataset")
    ctx.enqueue_function[bin_dataset_kernel[dtype]](
        data.unsafe_origin_cast[MutAnyOrigin](),
        bins_buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        quantiles_array.unsafe_origin_cast[MutAnyOrigin](),
        n_bins_array.unsafe_origin_cast[MutAnyOrigin](),
        Int32(max_n_bins),
        Int32(n_rows),
        Int32(n_cols),
        Int64(row_stride),
        Int64(col_stride),
        Int32(1) if bins_row_major else Int32(0),
        grid_dim=(blocks_x, n_cols),
        block_dim=256,
    )
    _ = bins_buf.unsafe_ptr()
