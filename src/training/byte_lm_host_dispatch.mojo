# SPDX-License-Identifier: Apache-2.0
# Host ByteLM uses the same native descriptor transport and ownership interface
# as GPU models. This table owns four existing model operations and profile readback.
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from training.byte_lm_config import ByteConfig, byte_lm_arithmetic_suffix
from training.byte_lm_host_execution import byte_host_logits_native, byte_host_next_native, byte_host_loss_native, byte_host_train_native

comptime BYTE_HOST_NATIVE_OPERATION_COUNT = 5


def byte_host_operation(op: Int, addresses: List[Int], words: List[Int], scalars: List[Float64]) raises -> Int:
    if len(words) != 15 or (words[9] != 0 and words[9] != 1):
        raise Error("byte LM host: invalid model configuration descriptor")
    var cfg = ByteConfig(words[0], words[1], words[2], words[3], words[4], words[5],
        words[6], words[7], words[8], words[9] == 1)
    cfg.validate()
    var use_threads = words[10]
    var thread_count = words[11]
    if use_threads != 0 and use_threads != 1:
        raise Error("byte LM host: threaded must be 0 or 1")
    if thread_count < 0 or thread_count > 1024:
        raise Error("byte LM host: threads must be in [0, 1024] (0: one per physical core)")
    if op == 4:
        if len(addresses) != 1 or addresses[0] == 0 or len(scalars) != 0:
            raise Error("byte LM host: invalid native profile output")
        MutPointer[String, MutUntrackedOrigin](unsafe_from_address=addresses[0])[0] = cfg.profile()
        MutPointer[String, MutUntrackedOrigin](unsafe_from_address=addresses[0])[1] = byte_lm_arithmetic_suffix()
        return 0
    if op == 3:
        if len(addresses) != 8 or len(scalars) != 5:
            raise Error("byte LM host: train step expects eight buffers and five optimizer scalars")
        if words[14] < 0:
            raise Error("byte LM host: completed_steps must not be negative")
        return byte_host_train_native(addresses, cfg, scalars, words[14])
    if len(scalars) != 0:
        raise Error("byte LM host: inference takes no optimizer scalar descriptors")
    if op == 2:
        if len(addresses) != 2:
            raise Error("byte LM host: expected 2 addresses")
        # lane x7b: the trainer's program (one algorithm with the GPU
        # columns); the thread words cap its host session's task count.
        return byte_host_loss_native(addresses, cfg, use_threads, thread_count)
    if len(addresses) != 3:
        raise Error("byte LM host: expected 3 addresses")
    var dims: List[Int] = [words[12], words[13]]
    if op == 0:
        return byte_host_logits_native(addresses, dims, cfg, use_threads, thread_count)
    if op == 1:
        return byte_host_next_native(addresses, dims, cfg, thread_count)
    raise Error("byte LM host: unknown native operation")


def byte_host_lists_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`byte_host_operation` behind one thin C entry, over THE CALLER'S OWN REQUEST LISTS (lane w57-trainer,
    2026-12-13): the address span holds two words, the address of the caller's `List[Int]` of buffer addresses and
    the address of its `List[Int]` of the fifteen configuration words, both borrowed for the call. Nothing is copied
    and no list is built here (an empty scalars list holds no storage): the entry adds one indirect call to the direct
    call the LmByte member (training/byte_lm_member.mojo LanguageModelInference) made before, and nothing else. The
    inference operations (0 logits, 1 next bytes, 2 loss, 4 profile), which take no optimizer scalar; operation 3
    (a train step) is refused by `byte_host_operation`'s own scalar count check. The entry is asked ONCE per inference
    state (training/seam_byte_host.mojo) and kept; in a split build it is the neural stack unit's, which already
    compiles the host byte LM for its trainer and session tables, so the lmbyte unit compiles none of it."""
    try:
        if result == 0 or na != 2 or aa == 0:
            raise Error("byte LM host: the lists entry takes its two request lists and a result word")
        var spans = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var addresses = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=spans[0])
        var words = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=spans[1])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = byte_host_operation(
            op, addresses[], words[], List[Float64]())
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


# (lane lock-fix2, 2026-12-10) ByteHostNativeTable / BYTE_HOST_NATIVE_TABLE (a process slot with no accessor in src or
# tools) deleted, and with it its one entry `byte_host_native_v1` and BYTE_HOST_NATIVE_ABI, which nothing else named:
# the member (training/byte_lm_member.mojo) and the checks call `byte_host_operation` directly. Recoverable at
# a4125cdc75.
