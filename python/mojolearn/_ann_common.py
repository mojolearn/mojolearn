# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The ANN expansion's shared part: the saved-model and family owner
connections (`_ARCHIVE`, `_FAMILY` and their contexts) and the resident and
saved index bases every index module builds on.

`_expansion_ann.py` is the door that holds the public names and registers
the indexes' save schemas; each index (and TSNE, the manifold family's, in
`_manifold_tsne.py`) lives in its own module.
"""
# glue: once at import. The classes and functions defined below keep
# `mojolearn._expansion_ann` as their module, as when they were defined in
# that file: pickles, the device table rows, `_native_*` recipe keys and the
# generated API pages all name them there.
globals()["__name__"] = __package__ + "._expansion_ann"
from . import _native_archive_bridge, _native_family_bridge
from ._native_method_marker import native_method as _native_ann_method
from ._mode import NumericModeMixin

# The compiled saved-model owner, connected once at import: `save` of
# CagraIndex, IVFSQIndex and IVFRaBitQIndex is one native call that writes
# the schema registered at the end of this module
# (bindings/archive_schema_native_door.mojo).
_ARCHIVE, _ARCHIVE_CONTEXT = _native_archive_bridge.connect()
# The classical family owner, connected once at import: the indexes' `fit`
# and `refine` are one native call each (bindings/neighbors_ann_native_door.mojo).
_FAMILY, _FAMILY_CONTEXT = _native_family_bridge.connect("cluster")
from . import _backend  # noqa: E402


def _ann_int(owner, name, v):
    if isinstance(v, bool) or not isinstance(v, int):
        raise TypeError(f"mojolearn {owner}: {name} must be an int, got {type(v).__name__}")
    return int(v)


class _AnnResident:
    """THE RESIDENT INDEX (lane/py-dn-ann, 2026-09-28; x_ann/resident.mojo,
    the x_ann half of DEVIATION 1804's closure). A GPU binding keeps the
    fitted index on the device under a handle made at the first search and
    reused while the index arrays are the same objects at the same addresses
    and shapes; every later search uploads only its queries (and a caller's
    filter). A binding without the resident index (the CPU host binding,
    which already reads the caller's arrays in place, or an older build)
    takes the per-call door. `neighbors.py::_resident_index_handle`'s rule."""

    _KIND = None

    # The resident handle (`_resident_handle`, `_resident_key`,
    # `_resident_arrays`, `_materialize_device_arrays`, `_release_resident`)
    # is native: bindings/neighbors_ann_native_door.mojo and
    # bindings/neighbors_ann_query_native_door.mojo (lane pyout-small-families
    # deleted the uncalled Python copies).

    # No Python `__del__`: dropping an instance releases its device index
    # through the native finalizer connected at the end of this module
    # (`_native_archive_bridge.lifetime`, bindings/host_archive_lifetime_door.mojo).

    def __getstate__(self):
        """No handle crosses a pickle or a deepcopy: it means something only
        in the process and registry that minted it."""
        return _FAMILY(self, "family_xn_ann_getstate", (), _FAMILY_CONTEXT)


class _AnnSaved:
    """save / load for the ann indexes: an npz holding the constructor's int
    parameters, the fitted ints and the index arrays with their dtype and
    shape, and the tier. A loaded index searches; it does not rebuild.
    No arithmetic: the arrays are written and read back byte for byte, and
    the native reader refuses any dtype cast."""

    _SAVE_FORMAT = None
    _SAVE_PARAMS = ()      # constructor parameters, all int
    _SAVE_FITTED = ()      # fitted int attributes
    _SAVE_ARRAYS = ()      # (attribute, typestr)

    def save(self, path):
        """Write the fitted index to `path` as an ``.npz`` file.

        The file holds the constructor parameters, the fitted sizes, the index
        arrays exactly as `fit` left them, and the numeric mode. Reload it with
        `load`; a loaded index searches without rebuilding.

        Parameters
        ----------
        path : str or path-like
            Destination file.

        Returns
        -------
        path : str or path-like
            The path written.

        Raises
        ------
        RuntimeError
            If the index has not been fitted.
        """
        return _ARCHIVE(self, "archive_save", (path,), _ARCHIVE_CONTEXT)

    # One native call (bindings/host_archive_native_door.mojo `host_archive_ann`,
    # from the layout connected at the end of this module).
    @classmethod
    def load(cls, path, *, device=None):
        """Load an index written by `save`.

        The arrays are read back byte for byte; a file whose arrays have a
        different dtype, or that was saved by another class, is refused.

        Parameters
        ----------
        path : str or path-like
            File written by `save`.
        device : {None, 'gpu', 'cpu'}, default None
            Where the loaded model runs, as the constructor's `device`. None
            uses this installation's device, 'cpu' runs on the CPU and 'gpu'
            requires a GPU installation. Other values raise ValueError.

        Returns
        -------
        index
            A fitted index of this class, ready to `search`.

        Raises
        ------
        ValueError
            If the file was saved by another class or does not hold this
            class's parameters.
        """
        return _ARCHIVE(cls, "host_archive_load", (path, device), _ARCHIVE_CONTEXT)


