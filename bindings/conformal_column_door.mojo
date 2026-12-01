# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The column a conformal call runs on (lane cov-nf-c-gpu-conformal, 2026-12-01, the GPU-gap round): every door that
computes admits its `device` word with `conf_image` (UNPACK) and hands its request to `conf_run` (RUN).

- `conf_image`: None for the host column (an explicit device="cpu" beside a GPU set, or a CPU-only installation,
  whose context holds no GPU image), else the GPU image `_mojolearn_x_conformal` connected at import
  (python/mojolearn/_conformal_door.py, context key `conformal_gpu_image`). A GPU installation whose image did not
  load refuses in words; the call never runs the host column in its place (the selector refuses, never widens).
- `conf_run`: the host column (conformal/run.mojo `run_host`, GIL released) or the image's `x_conformal_run` (it
  releases the GIL itself and returns None or the error's text).

One decision per public call, from words the door already holds; nothing per row. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_call, py_type, py_get
from bindings.py_attr import py_attr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.conformal_unpack import conf_device_admit
from conformal.request import ConfReq
from conformal.run import run_host


def conf_image(word: PythonObject, who: String, context: PythonObject) raises -> PythonObject:
    """The image that runs a call (None: the host column), decided once from the admitted device word."""
    var device = conf_device_admit(word, who, context)
    if device.host_beside:
        return PythonObject(None)
    var image = py_get(context, PythonObject("conformal_gpu_image"), PythonObject(None))
    if image is None:
        return image
    if py_type(image) is native_loaded_module("builtins").str:
        raise Error("ImportError: " + who + " needs the compiled GPU binding _mojolearn_x_conformal: "
                    + String(image))
    return image


def conf_run(image: PythonObject, req: ConfReq) raises:
    """RUN of one request on the chosen column. The request's buffers are the door's, alive through this call."""
    var words = req.words()
    var address = Int(words.unsafe_ptr())
    var count = len(words)
    if image is None:
        var failure = String("")
        with GILReleased(Python()):
            try:
                run_host(address, count)
            except error:
                failure = String(error)
        _ = len(words)
        if failure != "":
            raise Error(failure)
        return
    var got = py_call(py_attr(image, "x_conformal_run"), PythonObject(address), PythonObject(count))
    _ = len(words)  # the words were read in place by the entry above
    if got is not None:
        raise Error(String(got))
