# SPDX-License-Identifier: Apache-2.0
"""Ordered data-parallel byte LM training and the ordered gradient sum.

Uses the existing IDENTICAL model kernels. Shard gradients (each a mean CE)
are SUMMED, not averaged. Keep logical_shards, shard order, shape, inputs and
starting state fixed when changing the number of physical devices. Hardware
identity requires cloud qualification; this module alone is not evidence.
"""

class ParallelByteLanguageModelTrainer:
    """Byte LM training over several GPUs, or in less GPU memory than one model.

    Construct from a ``LanguageModelTrainer.state_dict()``. Every schedule runs
    the same IDENTICAL model kernels and sums the logical shards' gradients in
    a fixed left fold, so the logical shard count and order, not the number of
    physical devices, decide the result. No GPU is opened until the first
    step or export, and import does no device work.

    ``schedule`` chooses how the model is placed:

    * ``"replica"`` (default): every device holds a resident model replica.
      ``devices=(0,)`` replays the logical shards on one GPU. AdamW moments
      and rollback copies are owned in disjoint device ranges when
      ``pool_optimizer`` is True (the default for this schedule); False keeps
      complete optimizer replicas.
    * ``"model_pool"``: one model whose decoder layers and optimizer state are
      owned by the selected devices; the embedding and head live on
      ``devices[0]`` and each layer must fit its owner. Layers run in turn:
      this pools capacity and makes no speedup claim. At most
      ``min(64, n_layers + 1)`` devices.
    * ``"offload"``: one device, one decoder layer resident at a time; the
      parameters, optimizer state, gradient sums and saved activations live in
      host memory. A decoder layer plus the embedding and head must fit the
      device. It trades transfers and recomputation for GPU memory.

    The schedule is fixed at construction. ``pool_optimizer`` applies to the
    ``"replica"`` schedule only; None means True there and False otherwise.
    """

    def __init__(self, state, *, devices=(0,), logical_shards=1, pool_optimizer=None, schedule="replica"):
        # One native admission; the schedule is resolved here, once, into the
        # native owner (bindings/parallel_byte_native_door.mojo).
        return _native_parallel_byte("init", (self, state, devices, logical_shards, pool_optimizer, schedule))

    @property
    def step_(self):
        return _native_parallel_byte("step", (self,))

    @property
    def _state(self):
        # Diagnostic: a detached copy of the native owner's admitted state.
        return _native_parallel_byte("admitted_state", (self,))

    def _open(self):
        return _native_parallel_byte("open", (self,))

    def train_step(self, shards):
        """Consume exactly logical_shards microbatches; return per-shard losses.

        Each microbatch has shape (batch, length + 1). The loss vector retains
        logical order; no host floating-point reduction participates in training.
        """
        return _native_parallel_byte("train_step", (self, shards))

    def train_step_from(self, batches, steps):
        """Run one step on batches read straight from a token corpus.

        Equivalent to ``train_step([batches.ids(s) for s in steps])``: shard
        ``k`` is the batch of step index ``steps[k]``, read from the corpus
        file without building an array per shard.

        Parameters
        ----------
        batches : mojolearn.lm_corpus.TokenBatches
            Batches whose ``batch`` and ``length`` match this trainer's.
        steps : list or tuple of int
            One step index per logical shard, each at least 0.

        Returns
        -------
        dict
            The same record ``train_step`` returns.

        Examples
        --------
        >>> trainer.train_step_from(batches, [0, 1])  # two logical shards  # doctest: +SKIP
        """
        return _native_parallel_corpus("batches_parallel_step", (batches, self, steps))

    def state_dict(self, *, rank=0):
        """Export the state in the portable byte-LM state format: replica
        ``rank`` for ``"replica"``, the complete canonical state otherwise."""
        return _native_parallel_byte("state", (self, rank))

    def export_raw(self, *, rank=0, into=None):
        """The four state arrays of one replica, freshly downloaded, as
        `{'parameters', 'm', 'v', 'flags'}` with NO admission pass. For
        hashing and streaming a checkpoint at scale: `state_dict()` runs
        `_validate_state`, which copies and scans every state array (the scans
        are native since lane/py-lm, but the copies remain), which a per-step
        hash chain need not pay. What comes back is bytes for a digest or a file, not a
        state that anything may train from; a restore still enters through
        `_validate_state`.

        `into`, when given, is a dict with exactly those four keys holding
        caller-owned buffers (float32[n_total] three times, int32[n_tensors]
        for flags) that are written in place and returned as the dict;
        nothing is allocated. The bytes are the same as the no-argument
        form's. Each buffer must be a writable, C-contiguous, one-dimensional
        buffer of exactly its element count and dtype; anything else is
        refused before anything is written."""
        return _native_parallel_byte("export_raw", (self, rank, into))

    def set_lr(self, lr):
        """Set the learning rate every replica uses at its NEXT update (a
        per-step schedule computed on the host). The value is admitted as
        float32 exactly as the constructor's `lr` is (finite, positive);
        the native session applies it through `byte_lm_parallel_set_lr`
        and returns the float32 bits it stored, which must be the bits
        that were sent. The exported state's `config['lr']` follows, so a
        checkpoint written after this call records the rate in effect."""
        return _native_parallel_byte("set_lr", (self, lr))

    def export_gradients(self, *, rank=0, into=None):
        """The summed gradient of the last committed step, float32[n_total].
        `into`, when given, is a caller-owned float32[n_total] buffer written
        in place and returned; nothing is allocated (same bytes)."""
        return _native_parallel_byte("export_gradients", (self, rank, into))

    def shard_gradient(self, ids):
        """One logical shard's gradient from the CURRENT state, with no
        update: `(loss, float32[n_total] Array)`. The worker half of a step
        whose shards run in other processes, on any vendor
        (`mojolearn.cross_vendor`). Same kernels as one shard of
        `train_step`."""
        return _native_parallel_byte("shard_gradient", (self, ids))

    def apply_gradient(self, total):
        """Commit one step with `total`, the ordered left fold of every
        shard's gradient (`mojolearn.cross_vendor.ordered_fold`). The update
        is the one `train_step` runs after its own fold."""
        return _native_parallel_byte("apply_gradient", (self, total))

    # ---- the device fold for a live worker (mojolearn.cross_vendor, chained) ----

    def _require_fold(self):
        return _native_parallel_byte("require_fold", (self,))

    @property
    def has_device_fold(self):
        """True when the binding folds on the device (a live worker uses it
        instead of `cross_vendor.ordered_fold` on the host)."""
        return _native_parallel_byte("has_device_fold", (self,))

    def fold_reset(self, prefix=None):
        """Start this worker's device fold: empty, or from `prefix`, an
        already folded run of the shards before this worker's block."""
        return _native_parallel_byte("fold_reset", (self, prefix))

    def shard_gradient_fold(self, ids):
        """One shard's gradient, folded into the device total with the
        ordered add `train_step` uses; returns the loss. No update."""
        return _native_parallel_byte("shard_gradient_fold", (self, ids))

    def fold_add(self, gradient):
        """Fold a host-held shard gradient into the device total."""
        return _native_parallel_byte("fold_add", (self, gradient))

    def fold_export(self, *, into=None):
        """The device fold's total, as float32 bytes. With `into` (a
        caller-owned float32[n_total] buffer) the total is written there
        and `into` is returned instead, with no allocation and no copy to
        `bytes`; its bytes are the ones the no-argument form returns."""
        return _native_parallel_byte("fold_export", (self, into))

    def optimizer_ownership(self):
        """Actual native ownership and moment/rollback/reduction bytes per
        device; for ``"model_pool"`` the records of :meth:`model_ownership`.
        Refused for ``"offload"``, whose state lives on the host."""
        return _native_parallel_byte("ownership", (self,))

    def model_ownership(self):
        """``"model_pool"`` only: the canonical parameter and state
        allocations of each owned chunk. Counts exclude copied kernel weights,
        activations and workspaces; they are not a total GPU-memory estimate."""
        return _native_parallel_byte("model_ownership", (self,))

    def checkpoint(self):
        """Portable state plus the logical reduction contract required for replay."""
        return _native_parallel_byte("checkpoint", (self,))

    @classmethod
    def from_checkpoint(cls, checkpoint, *, devices=(0,), pool_optimizer=None, schedule="replica"):
        """Restore from :meth:`checkpoint` onto ``devices`` with ``schedule``
        (as for the constructor); any schedule replays any checkpoint."""
        return _native_parallel_byte("from_checkpoint", (cls, checkpoint, devices, pool_optimizer, schedule))

    def close(self):
        """Release device resources. Export/checkpoint before closing to retain state."""
        return _native_parallel_byte("close", (self,))

    def __enter__(self):
        return _native_parallel_byte("enter", (self,))

    def __exit__(self, *exc):
        return _native_parallel_byte("close", (self,))


def ordered_sum_gradients(parts, *, device=None):
    """Sum gradient shards in their given order: shard zero, then shards 1..K-1 added one at a time.

    Separate from ``training.accumulate_grads``, whose balanced-tree contract is
    unchanged. Neither this fold nor the byte-LM fold divides by shard count.

    Parameters
    ----------
    parts : list of lists of float32 arrays
        One list of gradient tensors per shard, every shard with the same tensors.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    list of mojolearn.Array
        The summed tensors, in the order of the first shard.
    """
    return _native_ordered_sum("ordered_sum", (parts, device))


# TOMBSTONE: SAMBA (removed by Andrew's direction, 2026-12-01: its blocks are public layer kinds of Sequential; not maintained as a model) deleted 2026-12-01 by bfa2349717; code recoverable at bfa2349717^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA.patch
# (`ParallelNeuralTrainer`, ordered multi-GPU gradients for SambaStack, its only remaining arm, with
# `_parallel_neural.py`, `_parallel_neural_admission.py` and `_native_parallel_neural_worker.py`.)


def _connect_parallel_byte_native():
    # glue: import-time ABI connection only. Product methods hand off once to
    # native Mojo (bindings/parallel_byte_native_door.mojo), which admits the exact
    # trainer class and the installed binding's schedule descriptor table.
    from . import _backend
    from ._array import Array
    from ._byte_lm_config import ByteLanguageModelConfig
    from ._native_host_owner import _binding as _tokenizer_binding
    from ._host_import_aliases import connect_owners  # the byte trainer owner, at this module's import (lane host-owner-load-1)
    connect_owners("_mojolearn_runtime_byte_trainer_host")
    runtime = _tokenizer_binding()._module.parallel_byte_call
    mode = _backend.default_mode()
    vendor = _backend.vendor()
    try:  # glue: installed byte-LM binding selection at import
        selected = _backend.binding("_mojolearn_byte_lm", mode)
    except (ImportError, ValueError):
        # ValueError: a CPU-only install refuses a non-identical tier by
        # name (_backend._cpu_only_binding); it imports the same way.
        # A set built without the byte LM still imports: merged_groups.json
        # packs `_mojolearn_byte_lm` into the Linux identical set only, and
        # only with MOJOLEARN_PACKAGE_BYTE_LM=1, so a Linux process in fast
        # mode (or any set built with it off) has none. The byte-LM trainers
        # then refuse at use ("Byte-LM numeric mode is not installed",
        # bindings/parallel_byte_native_door.mojo) instead of the whole package
        # failing at `import mojolearn` (AMD verify fast, 2026-10-23).
        modes = {}
    else:
        # The registry validates the installed CPU owner before constructing its
        # legacy adapter. Cache its stored native module, never adapter methods.
        # Byte-LM owns registered Mojo types: preserve the one-mode-per-process
        # contract, including a fresh process selected as Apple fast at import.
        # On CPU the adapter's binding() already returns the host module itself.
        modes = {mode: selected}  # glue: installed native mode connection
    runtime("initialize", (Array, ByteLanguageModelConfig, modes, vendor))
    runtime("admit_class", (ParallelByteLanguageModelTrainer,))
    return runtime


_native_parallel_byte = _connect_parallel_byte_native()


def _connect_parallel_corpus_native():
    # glue: import-time connection only. The corpus-fed step is one native
    # call (bindings/lm_corpus_public_native_door.mojo, batches_parallel_step):
    # the batches owner is admitted there and its rows gathered natively.
    from ._native_host_owner import _binding as _tokenizer_binding
    from ._host_import_aliases import connect_owners  # the catalog owner, at this module's import (lane host-owner-load-1)
    connect_owners("_mojolearn_runtime_catalog_host")
    return _tokenizer_binding()._module.lm_corpus_public_call


_native_parallel_corpus = _connect_parallel_corpus_native()


def _connect_ordered_sum_native():
    # glue: import-time ABI connection only. The ordered gradient sum is one
    # native call (bindings/parallel_mlp_native_door.mojo `ordered_sum_public`):
    # the training image's mode, vendor and primitive entry, and the optimizer
    # owner's admission context, connected once here.
    from . import _backend
    from ._training_impl import _OPT_CONTEXT
    from ._native_host_owner import _binding
    from ._host_import_aliases import connect_owners
    connect_owners("_mojolearn_runtime_parallel_host")
    module = _binding()._module
    try:
        training_binding = _backend.binding("_mojolearn_training", _backend.default_mode())
    except (ImportError, ValueError):
        # glue: an install without the selected tier (a CPU-only install under
        # MOJOLEARN_NUMERIC_MODE=fast) still imports; the ordered sum then
        # refuses at use (bindings/parallel_mlp_native_door.mojo `_mlp_mode`).
        training_binding = None
    if training_binding is not None:
        module.parallel_mlp_call("initialize", (training_binding, _backend.default_mode(), _backend.vendor(),
                                                _OPT_CONTEXT))
    return module.parallel_mlp_call


_native_ordered_sum = _connect_ordered_sum_native()
