# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The periodic checkpoint writer of a Sequential fit (lane dist-train, 2026-12-07; autograd/model_fit_plan.mojo
THE FIT PLAN): `Sequential.fit(..., checkpoint_every=k, checkpoint_path=path)` writes `path` every k optimizer
batches, at a batch boundary, through the core's one Sequential checkpoint builder (autograd/model_checkpoint.mojo
`model_checkpoint_build`, the words `save_checkpoint` writes) and the atomic writer (training/checkpoint.mojo
`save_checkpoint_sha256`: the file is replaced whole, so a kill during a write leaves the previous checkpoint).

The fit (autograd/model.mojo `_fit_period_checkpoint`) has already written the arrays the hook names: the parameters
and optimizer buffers read back once, the training state with the data position (FS_ARRAY_BATCH, FS_ARRAY_PART:
autograd/model.mojo THE ARRAY POSITION) and the completed epochs' loss words. This writer only builds and writes:
once per period, never per batch. A `from_checkpoint` of the file and `fit(..., resume=True)` continue at the next
batch with no step lost or repeated.

No verify sidecar is written for a periodic checkpoint (save_checkpoint's `.verify.json` runs a predict of the
model): the file is the training state."""
from autograd.model_checkpoint import model_checkpoint_build
from autograd.model_fit_plan import FitCheckpointHook
from training.checkpoint import save_checkpoint_sha256

# the save words' positions (sequence/sequential_member.mojo `_save_words`): the epochs run and the class count
comptime _IP_N_ITER = 13
comptime _IP_CLASS_COUNT = 14
# the classes descriptor's rows word (core/cast_in.mojo CastIn words: address, kind, item size, rows, ...)
comptime _CLASSES_ROWS = 3


def fit_checkpoint_write(address: Int) abi("C") -> Int:
    """The hook's checkpoint, built and written (0), or refused (1, the words in the hook's `error`)."""
    var h = UnsafePointer[FitCheckpointHook, MutUntrackedOrigin](unsafe_from_address=address)
    try:
        var ip = h[].ip.copy()
        if len(ip) <= _IP_CLASS_COUNT:
            raise Error("RuntimeError: mojolearn core: the fit's checkpoint words are damaged")
        ip[_IP_N_ITER] = h[].n_run
        var classes = h[].classes.copy()
        if len(classes) > _CLASSES_ROWS:
            # a labels fit: the classes the label sort found before the loop (its dispatch set the count)
            ip[_IP_CLASS_COUNT] = h[].class_count
            classes[_CLASSES_ROWS] = h[].class_count
            if h[].class_count < 1:
                classes = List[Int]()
        var ck = model_checkpoint_build(h[].prog, h[].addrs, ip, h[].fp, classes)
        _ = save_checkpoint_sha256(h[].path, ck)
        h[].written += 1
        return 0
    except error:
        h[].error = String(error)
        return 1
