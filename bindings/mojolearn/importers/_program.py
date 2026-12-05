# SPDX-License-Identifier: Apache-2.0
"""Import an exported model into a native program."""
# Owner clarification 2026-10-27: an API break is allowed to keep graph capture
# outside product execution. Import accepts exported artifacts, never a Python
# model, exporter, serialization callback or implicit changed-weight refresh.
from __future__ import annotations

from ..ops import Program, Session
from ._graph import GraphIR, UnsupportedModel

__all__ = ["import_model", "ImportedProgram"]


class ImportedProgram(Program):
    """An imported model, run in one call.

    Made by :func:`mojolearn.import_model`. :meth:`run` takes one array per
    model input, of the shape listed in :attr:`inputs`, and returns the
    model's outputs.

    Attributes
    ----------
    inputs : list of tuple
        ``(name, shape, dtype)`` of each model input, in the order
        :meth:`run` takes them.
    outputs : list of tuple
        ``(name, shape, dtype)`` of each output, in the order :meth:`run`
        returns them. An ``argmax``, ``TopK`` indices or ``NonMaxSuppression``
        output has dtype ``'int32'``; the others are ``'float32'``.
        A ``NonMaxSuppression`` output has a fixed shape where ONNX returns
        a variable number of rows: ``num_batches * num_classes *
        min(max_output_boxes_per_class, num_boxes)`` rows (one when that is
        0), whose leading rows are the ``[batch, class, box]`` rows ONNX
        returns, in the same order, followed by ``[-1, -1, -1]`` rows; the
        selected count is the number of rows before the first ``-1``. When
        other nodes of the model read it, it comes back as ``'float32'``, and
        every output computed from its rows (the boxes or scores gathered by
        the selected indices, for example) keeps that fixed length, ONNX's
        rows first, the rows past the count set to -1 for an integer output
        and 0 otherwise.
    """

    def __init__(self, session, info, inputs, outputs):
        _IMPORT_NATIVE(self, session, info, inputs, outputs, _IMPORT_CONTEXT)

    # `self` is positional-only: CPython then never compares a keyword name
    # with a parameter name, so a str subclass key's Python __eq__ cannot run
    # before the native door refuses it.
    def run(self, /, *arrays, **named):
        """Run the model on new input arrays.

        Pass one array per input, in the order of :attr:`inputs`, or by
        input name as keywords. Each array must have that input's shape; any
        bool, integer or float dtype is used as float32, except that an
        integer input the model reads as indices (such as a language model's
        token ids) takes an integer array of ids. Returns one array
        for a model with one output, else a tuple in the order of
        :attr:`outputs`.
        """
        return _RUN_NATIVE(self, arrays, named)

    def run_torch(self, *tensors):
        """Run this imported artifact with PyTorch input and output tensors.

        Parameters
        ----------
        tensors : torch.Tensor
            One tensor per declared input, in input order and with its fixed
            shape. Tensor metadata is refreshed once per execution call.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Outputs on the first input's device. CUDA and ROCm tensors on
            GPU zero use device buffers; other inputs use host buffers.

        Examples
        --------
        >>> result = program.run_torch(torch.ones(8, 3))  # doctest: +SKIP
        """
        return _TORCH_RUN_NATIVE(self, tensors, None, False)


def import_model(source, *, shapes=None, numeric_mode=None, device=None):
    """Import an exported ONNX model for native inference.

    In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

    Parameters
    ----------
    source : str, bytes, pathlib.Path or GraphIR
        An ONNX file (opset 13 or later), or a graph returned by
        ``mojolearn.importers.onnx.read``. Export Python models before calling
        this function. The imported program owns a snapshot of the artifact's
        weights; import an updated artifact to replace them.
    shapes : dict, optional
        Fixed dimensions for inputs whose sizes the artifact leaves open,
        by input name, for example ``{"input": (8, 3)}``.
    numeric_mode : {'identical', 'fast'} or None, default None
        None uses the library default.

    Returns
    -------
    ImportedProgram
        Native program with input/output descriptors and ``run``/``save``
        methods. Float64 weights are rounded to float32; float16 and bfloat16
        weights are widened exactly.
        A ``NonMaxSuppression`` output keeps the fixed shape described in
        ``ImportedProgram.outputs`` (padded with ``[-1, -1, -1]`` rows where
        ONNX returns fewer), and so does every output computed from its rows.
        A ``Bernoulli`` node with a ``seed`` attribute draws from Mojolearn's
        own counter-based stream (not ONNX Runtime's): the same draw on every
        device and every run.

    Raises
    ------
    mojolearn.importers.UnsupportedModel
        The artifact contains unsupported operations, attributes or shapes.
    TypeError
        The source is not an exported artifact or a native reader graph.

    Examples
    --------
    >>> import mojolearn
    >>> prog = mojolearn.import_model("classifier.onnx", shapes={"input": (8, 3)})  # doctest: +SKIP
    >>> logits = prog.run([[1.0, 2.0, 3.0]] * 8)  # doctest: +SKIP
    """
    return _IMPORT_NATIVE(source, None, shapes, numeric_mode, _IMPORT_CONTEXT, device, None)


from . import _native_import_bridge  # noqa: E402
_IMPORT_NATIVE, _IMPORT_CONTEXT = _native_import_bridge.connect(
    Session, Program, ImportedProgram, GraphIR, UnsupportedModel)

# Import-time connections; runtime dispatch is selected from the admitted native owner.
_RUN_NATIVE = _IMPORT_CONTEXT["run_entry"]
_TORCH_RUN_NATIVE = _IMPORT_CONTEXT["torch_entry"]

# Register only when this importer module is loaded. This does not import
# optional frameworks; native program admission consumes the initialized owner.
import sys as _native_module_sys
from .._native_loaded_modules import connect_module as _connect_native_module
_connect_native_module(__name__, _native_module_sys.modules[__name__], ('_IMPORT_CONTEXT',))
