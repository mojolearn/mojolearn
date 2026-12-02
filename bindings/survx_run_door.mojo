# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device rule and RUN of the survx doors (lane cov-nf-b, GPU-gap round, 2026-12-01), host binding only.

Every survx operation has a host and a GPU implementation from one body (survx/reads.mojo for the reads; the
survival family's Cox model, host and device, for the Fine-Gray and cause-specific Cox fits). `survx_device` admits
the caller's `device` once per call (None, "gpu" or "cpu"; core/function_device.mojo's rule with both
implementations present). `survx_image` then names the image that runs a read: None for the host column (an
explicit device="cpu" beside a GPU set, or a CPU-only installation, whose context holds no GPU image), else this
family's GPU image `_mojolearn_x_survx` connected at import (python/mojolearn/_survx_door.py). A GPU installation
whose image did not load refuses in words: the call never runs the host column in its place. The survival family's
`surv_image` / `surv_run` (bindings/survival_unpack.mojo) is the same rule. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_call, py_get, py_type
from bindings.py_attr import py_attr
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice
from survx.reads import ReadWords, survx_reads_host

comptime _SURVX_HAS_GPU = True
comptime _SURVX_HAS_CPU = True


def survx_device(word: PythonObject, who: String, context: PythonObject, b: PythonObject) raises -> FunctionDevice:
    """The admitted device of one survx call (both implementations exist)."""
    return function_device_admit(word, who, _SURVX_HAS_GPU, _SURVX_HAS_CPU, context, b)


def survx_image(device: FunctionDevice, context: PythonObject, who: String, b: PythonObject) raises -> PythonObject:
    """The image that runs a survx read: None for the host column, else the GPU image `_mojolearn_x_survx`."""
    if device.host_beside:
        return PythonObject(None)
    var image = py_get(context, PythonObject("survx_gpu_image"), PythonObject(None))
    if image is None:
        return image
    if py_type(image) is b.str:
        raise Error("ImportError: " + who + " needs the compiled GPU binding _mojolearn_x_survx: " + String(image))
    return image


def survx_read_run(image: PythonObject, words: ReadWords) raises:
    """RUN of a read request: on the host cores with the GIL released, or the GPU image's `x_survx_run` (it
    releases the GIL itself and returns None or the error's text)."""
    if image is None:
        var failure = String("")
        with GILReleased(Python()):
            try:
                survx_reads_host(words.address(), words.count())
            except error:
                failure = String(error)
        if failure != "":
            raise Error(failure)
        return
    var got = py_call(py_attr(image, "x_survx_run"), PythonObject(words.address()), PythonObject(words.count()))
    _ = words.count()  # the words were read in place by the entry above
    if got is not None:
        raise Error(String(got))


def survx_cox_device(device: FunctionDevice) raises -> PythonObject:
    """The `device` word a survx fit hands the survival family's Cox door for its Cox steps: the caller's own
    choice, so an explicit "cpu" runs the host column and None / "gpu" the survival GPU image."""
    if device.host_beside:
        return PythonObject("cpu")
    return PythonObject(None)


def survx_image_run(image: PythonObject, address: Int, count: Int) raises:
    """RUN of a fit request on the GPU image (`x_survx_run`): the words at `address` stay alive for the call; the
    image releases the GIL itself and returns None or the error's text, raised here in the family's words."""
    var got = py_call(py_attr(image, "x_survx_run"), PythonObject(address), PythonObject(count))
    if got is not None:
        raise Error(String(got))
