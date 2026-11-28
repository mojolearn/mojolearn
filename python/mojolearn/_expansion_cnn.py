# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CNN LANE'S PUBLIC DOOR.

Owned by the `cnn` expansion lane. `mojolearn/__init__.py` imports this
module and makes every name in `__all__` public as `mojolearn.<name>`; a name
that is already public is refused at import. Put the classes here, or import
them here from the lane's own modules. Two optional hooks route a SAVED model
to the CPU (`mojolearn.host_model`); `_classical_host.py` merges them when it is
first imported, after the package, so both may rely on every module existing:

  CLASSICAL_HOST_BASENAMES     {"_mojolearn_x_cnn": "_mojolearn_x_cnn_host"}
  def classical_host_formats() -> {"mojolearn-<format>-1": {"Estimator": HostEstimator}}
                               import `_classical_host` INSIDE it and subclass
                               its `_HostBound`; never import it at module level
"""

__all__ = ["Conv2d", "Conv1d", "MaxPool2d", "AvgPool2d", "MaxPool1d", "AvgPool1d", "CNNClassifier", "BatchNorm2d", "BatchNorm1d",
           "Dropout2d", "AdaptiveAvgPool2d", "AdaptiveMaxPool2d", "BasicBlock",
           "GCNConv", "SAGEConv"]

# ONE MODULE PER ALGORITHM (lane py-algo-b3, 2026-11-28). This door held every
# CNN and graph layer, so an edit to one layer's glue was an edit to the file
# every CNN lane runs. The classes now live, moved whole, in their own modules
# over the one compiled layer owner (`_cnn_common.py` holds its connection and
# what the layers share); this door imports NONE of them at its top. A name is
# resolved here by importing its one module at its first read (`__getattr__`)
# and is then kept in this namespace, so `from mojolearn._expansion_cnn import X`,
# the package's lazy table (`_LAZY_NAMES` routes these names here) and `__all__`
# are what they were. Module NAMES only, never a static import (the selector
# seeds a lane that names a class with the module that defines it).
#: name -> the module that defines it (every top-level name this module had).
_EXPORTS = {
    **dict.fromkeys((
        "_digest_fields", "_native_xcnn_bridge", "_XCNN", "_XCNN_CONTEXT", "_BINDING", "_Layer", "_Dev",
        "_DEVICE_IO_OFF", "DeviceTensor", "to_device"), "_cnn_common"),
    **dict.fromkeys((
        "_device_table", "Conv2d", "Conv1d", "_Pool2d", "MaxPool2d", "AvgPool2d", "_Pool1dMixin", "MaxPool1d",
        "AvgPool1d", "_ReLU", "_Linear", "BatchNorm2d", "BatchNorm1d", "Dropout2d", "_AdaptivePool",
        "AdaptiveAvgPool2d", "AdaptiveMaxPool2d", "BasicBlock"), "_cnn_layers"),
    **dict.fromkeys((
        "_CheckMixin", "CNNClassifier"), "_cnn_classifier"),
    **dict.fromkeys((
        "GCNConv", "SAGEConv"), "_cnn_graph"),
}
#: what `dir()` of this module listed before the split
_DIR = frozenset(_EXPORTS) | {"__all__", "__builtins__", "__cached__", "__doc__", "__file__", "__loader__",
                              "__name__", "__package__", "__spec__"}


def __getattr__(name):
    # glue: once per name, at its first read: import the one module that defines it
    where = _EXPORTS.get(name)
    if where is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(f"{__package__}.{where}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(_DIR)  # glue: module attribute names for dir


# `_families.load_all()` (verify, the worker processes) loads every CNN class
# through `_families.EAGER_BEFORE`, which names the four `_cnn_*` modules
# (lane py-algo-b3, join edit in lane py-tables-1's file); this door loads none
# of them itself.
