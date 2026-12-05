# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The column a conformal call runs on (lane cov-nf-c-gpu-conformal, 2026-12-01, the GPU-gap round): every door that
computes admits its `device` word with `conf_image` (UNPACK) and hands its request to `conf_run` (RUN).

- `conf_image`: None for the host column (an explicit device="cpu" beside a GPU set, or a CPU-only installation,
  whose context holds no GPU image), else the GPU image `_mojolearn_x_conformal` connected at import
  (python/mojolearn/_conformal_door.py, context key `conformal_gpu_image`). A GPU installation whose image did not
  load refuses in words; the call never runs the host column in its place (the selector refuses, never widens).
- `conf_run`: the host column (conformal/run.mojo `run_host`, GIL released) or operation 0 of the image's typed
  table `x_conformal_native_api_v1` (GIL released; lane typed-core-L8 wave 5, was the by-name `x_conformal_run`).

One decision per public call, from words the door already holds; nothing per row. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_type, py_get
from bindings.conformal_unpack import conf_device_admit
from conformal.native_abi import CONFORMAL_NATIVE_ABI, CONFORMAL_NATIVE_COUNT, CONFORMAL_OP_DEVICE_RUN
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from conformal.request import ConfReq
from conformal.run import run_host
from bindings.py_scalars import builtin_types


def conf_image(word: PythonObject, who: String, context: PythonObject) raises -> PythonObject:
    """The image that runs a call (None: the host column), decided once from the admitted device word."""
    var device = conf_device_admit(word, who, context)
    if device.host_beside:
        return PythonObject(None)
    var image = py_get(context, PythonObject("conformal_gpu_image"), PythonObject(None))
    if image is None:
        return image
    if py_type(image) is builtin_types()[].t_str:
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
    # Lane typed-core-L8 wave 5: operation 0 of the image's typed table (`x_conformal_native_api_v1`,
    # conformal/native_entry.mojo), GIL released, connected once per process (a hit is one entry read and one
    # identity compare); its refusal propagates in its own words (was the by-name `x_conformal_run` export called
    # with two boxed integers, which returned its error text).
    var provider = neural_descriptor_connect_once(image, "x_conformal_native_api_v1", String(CONFORMAL_NATIVE_ABI),
                                                  CONFORMAL_NATIVE_COUNT)
    _ = neural_descriptor_execute(provider, CONFORMAL_OP_DEVICE_RUN, [address], [count], List[Float64]())
    _ = len(words)  # the words were read in place by the entry above
