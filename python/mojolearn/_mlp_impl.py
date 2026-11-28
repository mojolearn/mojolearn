# SPDX-License-Identifier: Apache-2.0
"""SmallMLPTrainer: the fixed 8-16-3 FP32 trainer, one native call per public method.

Every public method hands its arguments once to the native owner
`bindings/small_mlp_native_door.mojo` (`small_mlp_call` in the tokenizer host
binding), which validates them, selects the numeric mode and route, runs the
compiled training entries and builds the result. The trainer object holds only
its native state handle (`_handle`): parameters, AdamW moments, step counter,
settings and data schedule live in `core/small_mlp_state_impl.mojo`.

The checkpoint bytes are unchanged: the same canonical JSON/hex envelope and
SHA-256 as before, so files written by earlier releases load here and files
written here load there.

State, checkpoint and schedule validation are native; the Python copies
(`_validate_state`, `_decode_state`, `_schedule`, ...) were deleted
(pyout-neural-lm, 2026-11-11). The test-only Python twins `_array`, `_batch`,
`_require_mode`, `_encode_state`, `_encode_array`, `_canonical` and
`SmallMLPTrainer._binding` are gone too (lane py-lm-neural, 2026-11-14): the
native owner's admission (`_view`, the batch and shape refusals in
`small_mlp_native_door.mojo`) is the one refusal path.

`device=` is read once, at construction or restore, into the trainer's route
(the compiled program and training entries of that device); no method reads
it again. The CPU identical images are connected beside a GPU set at the
first device="cpu" admission, never at import (`_connect_cpu_device`).
"""
import os

from . import _backend, _linalg_impl, _training_impl
from ._array import Array

_NAMES = ('weight1', 'bias1', 'weight2', 'bias2')
_SHAPES = ((16, 8), (16,), (3, 16), (3,))
_TOTAL = 195
_STATE_SCHEMA = 'mojolearn.small-mlp-trainer.v1'
_FILE_SCHEMA = 'mojolearn.small-mlp-checkpoint.v1'
_FILE_LIMIT = 32768


class SmallMLPTrainer:
    """Trainer for a fixed 8-16-3 ReLU network with mean cross-entropy and AdamW.

    The model is ``Linear(8, 16) -> ReLU -> Linear(16, 3)``. Pass `weight1` (16, 8),
    `bias1` (16,), `weight2` (3, 16) and `bias2` (3,) as float32 buffers (NumPy arrays or
    `mojolearn.Array`); parameters and inputs are copied. Each batch has 1 to 256 rows
    of 8 features, with labels 0, 1 or 2. All arithmetic runs on the trainer's device in
    the numeric mode selected for the process (identical by default), and a state saved
    under one mode loads only under the same mode. Every array returned is a
    `mojolearn.Array`.

    A step either completes or leaves the state unchanged. No clipping, dropout, mixed
    precision, automatic differentiation or other layer shapes are supported.

    Parameters
    ----------
    weight1, bias1, weight2, bias2 : buffers
        Initial parameters, shapes as above.
    data_schedule : dict
        A small JSON-serializable description of your data order (for example a dataset
        hash, sample order and batch size). It is stored with the step counter and in
        checkpoints, so a resumed run can continue with the right next batch. It is not
        validated against the batches you pass; the trainer never fetches or reorders
        data.
    lr : float, default 0.001
        AdamW learning rate.
    betas : tuple of float, default (0.9, 0.999)
        AdamW moment decay rates.
    eps : float, default 1e-8
        AdamW epsilon.
    weight_decay : float, default 0.01
        AdamW decoupled weight decay.
    device : None, 'gpu' or 'cpu', default None
        Where the trainer runs. None is this installation's device. 'cpu' runs in
        identical mode and returns the same bits as the GPU.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> w1 = rng.standard_normal((16, 8)).astype(np.float32) * 0.1
    >>> w2 = rng.standard_normal((3, 16)).astype(np.float32) * 0.1
    >>> trainer = mojolearn.SmallMLPTrainer(w1, np.zeros(16, np.float32), w2, np.zeros(3, np.float32),
    ...                                     data_schedule={"batch_size": 32})
    >>> X = rng.random((32, 8), dtype=np.float32)
    >>> y = rng.integers(0, 3, 32)
    >>> out = trainer.train_step(X, y)
    """

    # Every method below is the API shell: one call into the native owner
    # (bindings/small_mlp_native_door.mojo), which checks the arguments, chooses the
    # route and builds the result. The object holds only `_handle`; native admission reads it from passive
    # instance storage and balanced calls retain no extra owner references.

    #: The trainer runs on both devices; its route is resolved at construction.
    _mojolearn_device = True
    #: A trainer built without its constructor runs on this installation's device.
    device = None

    def __init__(self, weight1, bias1, weight2, bias2, *, data_schedule,
                 lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, device=None):
        return _NATIVE('owner_create', (self, (weight1, bias1, weight2, bias2, data_schedule,
                                              lr, betas, eps, weight_decay, device)))

    def __del__(self):
        return _NATIVE('owner_close', (self,))

    @property
    def step_(self):
        """Number of optimizer steps taken."""
        return _NATIVE('owner_step', (self,))

    @property
    def weights_(self):
        """Current parameters as a dict: `weight1`, `bias1`, `weight2`, `bias2`."""
        return _NATIVE('owner_weights', (self,))

    def state_dict(self):
        """Return an independent snapshot of the full resumable state (weights, optimizer moments, settings, data schedule)."""
        return _NATIVE('owner_state_dict', (self,))

    def load_state_dict(self, state):
        """Restore a snapshot from `state_dict`. The snapshot is validated and copied before any live state changes."""
        return _NATIVE('owner_load_state_dict', (self, state))

    def train_steps(self, X, targets, k):
        """Run `k` consecutive training steps in one call.

        `X` has shape (k * batch, 8) and `targets` (k * batch,); minibatch ``i`` is
        rows ``i * batch`` to ``(i + 1) * batch``, each 1 to 256 rows. Returns a dict
        with `step`, `losses` (one per minibatch), and `loss`, `logits` and `gradients`
        of the last minibatch.
        """
        return _NATIVE('owner_train_steps', (self, X, targets, k))

    def predict_logits_sessions(self, inputs):
        """Logits of several independent batches with the current model, concatenated in the
        order given.

        Parameters
        ----------
        inputs : list of buffers
            float32 batches, each (rows_i, 8).
        """
        return _NATIVE('owner_predict_logits_sessions', (self, inputs))

    def predict_logits(self, X):
        """Logits (n_rows, 3) of `X` (n_rows, 8) with the current weights."""
        return _NATIVE('owner_predict_logits', (self, X))

    def loss_and_grads(self, X, targets):
        """Mean cross-entropy loss and parameter gradients of a batch, without a step.

        Use it with `apply_gradients` to accumulate microbatches yourself.

        Returns
        -------
        loss : float
        gradients : sequence of Arrays
            Gradients of `weight1`, `bias1`, `weight2`, `bias2`, in that order.
        """
        return _NATIVE('owner_loss_and_grads', (self, X, targets))

    def apply_gradients(self, gradients):
        """Apply one already-combined gradient with AdamW; returns the new step count.

        `gradients` must hold exactly the four parameter gradients, in the order `weight1`,
        `bias1`, `weight2`, `bias2`, otherwise `ValueError`.
        The update either completes or leaves the state unchanged.
        """
        return _NATIVE('owner_apply_gradients', (self, gradients))

    def train_step(self, X, targets, *, return_input_grad=False):
        """One AdamW training step on a batch.

        Parameters
        ----------
        X : buffer, shape (n_rows, 8)
            float32 batch, 1 to 256 rows.
        targets : buffer, shape (n_rows,)
            Labels 0, 1 or 2.
        return_input_grad : bool, default False
            Also return the gradient with respect to `X`.

        Returns
        -------
        dict
            `step` (the new step count), `loss` and `logits` from before the update,
            `gradients` (the four parameter gradients), and `input_grad` when requested.
        """
        return _NATIVE('owner_train_step', (self, X, targets, return_input_grad))

    def save_checkpoint(self, path):
        """Atomically save the full state to `path` in a bounded, pickle-free MLP checkpoint format."""
        return _NATIVE('owner_save_checkpoint', (self, path))

    @classmethod
    def from_checkpoint(cls, path, *, device=None):
        """Restore a trainer from `save_checkpoint` output, after checking its schema, size and hash.

        `device` is None, 'gpu' or 'cpu', as in the constructor.
        """
        return _NATIVE('from_checkpoint', (cls, path, device))


#: The compiled training entries the native owner calls, resolved once at import.
_TRAINING_ENTRIES = (
    'training_numeric_mode', 'training_vendor', 'mlp_sessions', 'mlp_sessions_rows', 'neural_arithmetic_profile',
)


def _image_entries(mode, training, sequence):
    # glue: once per image pair at import: the compiled ABI symbols the native
    # owner calls. `training` and `sequence` are zero-argument loaders.
    from types import BuiltinFunctionType
    module = training()
    entries = {'mode': mode}
    for name in _TRAINING_ENTRIES:  # glue: resolve existing compiled ABI symbols at import
        try:
            entry = getattr(module, name)
        except Exception:
            continue
        if isinstance(entry, BuiltinFunctionType):
            entries[name] = entry
    if 'training_numeric_mode' not in entries:
        raise ImportError('SmallMLPTrainer requires a compiled training binding')
    try:
        # the trainer's captured program (autograd/small_mlp_program.mojo);
        # loading the image publishes its program entry in the native table
        program = sequence().small_mlp_program
        if isinstance(program, BuiltinFunctionType):
            entries['small_mlp_program'] = program
    except Exception:
        pass
    return entries


def _connect_cpu_device():
    # glue: `device="cpu"` beside a GPU set: the CPU identical training and
    # sequence images, registered at import and loaded at the first
    # device="cpu" admission (fx-host-import,
    # `_native_family_bridge.cpu_load_later`) into the one table returned
    # here, filled in place; a trainer's route holds their entries, and a
    # trainer restored without construction connects them at its route
    # resolution through the table's `device_cpu_connect`
    # (bindings/small_mlp_native_door.mojo `_route_build`). A CPU-only
    # installation has no second set: its one set is the CPU's (None).
    if _backend._CPU_ONLY is not None:
        return None
    from ._native_family_bridge import cpu_load_later
    holder = {}
    cpu_load_later(holder, lambda: _load_cpu_device(holder))
    return holder


def _load_cpu_device(holder):
    # glue: once, at the first device="cpu" admission beside a GPU set. An
    # image that does not load records why, and the trainer that asks for it
    # says so.
    if 'identical' in holder:
        return
    # The route table is the manifest's (`_host_routes.routed_modules()`, read
    # once here): `_backend._HOST_MODULES` is read only by the CPU-only
    # selector (tools/test_lane_select_narrowing.py).
    from . import _host_routes
    routed = _host_routes.routed_modules()
    try:
        entries = _image_entries(
            'identical',
            lambda: _backend.load_host_module(routed['_mojolearn_training']),  # first CPU admission: the CPU image
            lambda: _backend.load_host_module(routed['_mojolearn_x_sequence']))  # first CPU admission: the CPU image
    except Exception as error:
        entries = type(error).__name__ + ': ' + str(error)
    holder['identical'] = entries


def _connect():
    # ABI connection at module import only; no trainer operation calls it.
    from ._native_classical_bridge import _state_context
    _backend.default_mode()  # fixes the process mode the native owner reads
    modes = {}
    for mode in ('identical', 'fast'):  # glue: connect native modes at package import
        try:
            modes[mode] = _image_entries(
                mode,
                lambda: _backend.binding('_mojolearn_training', mode),
                lambda: _backend.binding('_mojolearn_x_sequence', mode))
        except Exception as error:
            modes[mode] = type(error).__name__ + ': ' + str(error)
    return dict(trainer=SmallMLPTrainer, trainer_finalizer=vars(SmallMLPTrainer)["__del__"], array=Array, modes=modes,
                modes_cpu=_connect_cpu_device(), cpu_only=_backend._CPU_ONLY is not None,
                backend=vars(_backend), environ=os.environ._data, admission=_state_context())


from ._native_host_owner import _binding as _small_mlp_tokenizer_binding
# The parallel owner (small_mlp_call, small_mlp_finalize), at this module's
# import (lane host-owner-load-1).
from ._host_import_aliases import connect_owners as _connect_owners
_connect_owners("_mojolearn_runtime_parallel_host")
_SMALL_MLP_MODULE = _small_mlp_tokenizer_binding()._module
_NATIVE = _SMALL_MLP_MODULE.small_mlp_call
# glue: native state cleanup must also stay native when a constructed owner is
# decref'd inside another public operation or while unwinding an error.
from types import MethodType as _MethodType
SmallMLPTrainer.__del__ = _SMALL_MLP_MODULE.classical_attribute_descriptor(
    _MethodType(_SMALL_MLP_MODULE.small_mlp_finalize, {}))

_NATIVE('initialize', (_connect(),))
