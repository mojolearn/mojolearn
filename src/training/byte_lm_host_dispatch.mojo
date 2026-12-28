# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Host ByteLM uses the same native descriptor transport and ownership interface
# as GPU models. This table owns four existing model operations and profile readback.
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
        MutPointer[String, MutUntrackedOrigin](unsafe_from_address=addresses[0])[unsafe_offset=0] = cfg.profile()
        MutPointer[String, MutUntrackedOrigin](unsafe_from_address=addresses[0])[unsafe_offset=1] = byte_lm_arithmetic_suffix()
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


# (lane lock-fix2, 2026-12-10) ByteHostNativeTable / BYTE_HOST_NATIVE_TABLE (a process slot with no accessor in src or
# tools) deleted, and with it its one entry `byte_host_native_v1` and BYTE_HOST_NATIVE_ABI, which nothing else named:
# the member (training/byte_lm_member.mojo) and the checks call `byte_host_operation` directly. Recoverable at
# a4125cdc75.
