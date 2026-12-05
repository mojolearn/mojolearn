# SPDX-License-Identifier: Apache-2.0
"""RUN of a linalg kit result published as a training device array (no Python).

`lin_kit_train_output_run`: one training pool handle allocated by the training driver and kit matrix m's words copied
into it (`LinKit.to_train`), under the door's one GIL release. Moved out of bindings/linalg_ops_decomp_door.mojo
`_lin_dev_out` (lane typed-core-L11 wave 6, FW-OPT2), whose allocation (`lin_dev_new` -> `device_allocate`) and copy
were two releases with the owner's publication between them; the door publishes the handle after this returns. A
file of its own so the native checks that import bindings/linalg_ops_kit_run.mojo do not pull the training driver
into their images. Typed Mojo only, no Python import (tools/python_free_dirs.sh).
"""
from bindings.linalg_ops_kit_run import LinKit
from training.optimizer_native_api import OptimizerNativeDriver


def lin_kit_train_output_run(mut kit: LinKit, m: Int, driver: OptimizerNativeDriver, count: Int) raises -> Int:
    """A new training device array of `count` floats holding kit matrix m's words (one device copy; a host matrix
    uploaded once first). Returns the handle for the door to publish; if the copy fails the handle is freed here
    (one best-effort attempt, as the dropped public owner's finalizer freed it before)."""
    var handle = driver.allocate_device(count)
    try:
        kit.to_train(m, handle)
    except error:
        try:
            _ = driver.free_device(handle)
        except:
            pass
        raise error^
    return handle
