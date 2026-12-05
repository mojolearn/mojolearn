# SPDX-License-Identifier: Apache-2.0
"""Disjoint IVF candidate storage with replicated coarse centers.

A fitted/loaded index is partitioned without retraining its quantizer. Worker
processes retain only their candidate rows and keep that shard resident on
their GPU from the first search (lane/py-dn-ann, 2026-09-28). Coarse centers and queries are replicated. Building the original
index and extending a distributed index are outside this API.
"""
__all__ = ['DistributedIVFIndex']

from ._ivf_impl import IVFIndex as _IVFIndex
from . import _native_parallel_shard as _shard
from ._native_parallel_shard import _native_parallel_shard


def _ivf_table_keys():
    # glue: once at import, the (tier, vendor) key of the IVF image whose native table the owner calls (shard plan,
    # shard merge, distance finalize; core/parallel_entry_table.mojo), and its CPU twin's for a host pool. A CPU
    # install's IVF table is published by `_mojolearn_ivf_host` alone (the search-only host binding publishes
    # none): load it. Moved here from the shared shard module (lane untangle-bridges-2, 2026-12-02).
    from . import _backend
    from ._native_table_key import connected_key
    key = connected_key("_mojolearn_ivf")
    if key is not None and key[1] == 0:
        try:
            _backend.load_host_module("_mojolearn_ivf_host")  # import-time: its init publishes the table
        except ImportError:
            pass
    return {"ivf": key}, {"ivf": _shard._host_table_key("_mojolearn_ivf")}


_IVF_KEYS, _IVF_HOST_KEYS = _ivf_table_keys()
# Import-time class metadata; admission, storage and partial searches are native. The shard workers call the
# image's IVF-Flat operations table (the module's `ivf_native_key`), not exports by name.
_shard.register(ivf_class=_IVFIndex,
                worker_bindings={"_mojolearn_ivf": _shard._connect_binding("_mojolearn_ivf", (), ("ivf_numeric_mode",))},
                table_keys=_IVF_KEYS, host_table_keys=_IVF_HOST_KEYS)


class DistributedIVFIndex:
    """Context-managed search over disjoint stored candidate shards.

    ``from_index(index, devices=(0, 1))`` preserves the global coarse quantizer
    and its selected probes. Local IDs are monotonic maps of original IDs, so
    exact-distance ties retain original row order. Final selection uses squared
    distances; Euclidean rooting occurs only after the global order is fixed.
    Individual shards and all coarse centers must each fit on one GPU.
    """
    # py-out-owed: bindings/parallel_shard_native_door.mojo:1497 state kept by the door: the shard plan's global-id maps (int32 Arrays the result's merge reads, ParallelIvfOwner.maps / map_addrs); and the worker's shard store (bindings/parallel_neighbor_worker_door.mojo:508 a door-minted partial-index handle in a Python tuple, :560 the plan-derived shard tables in a snapshot dict)
    def __init__(self):
        _native_parallel_shard('ivf_init', (self,))

    @classmethod
    def from_index(cls, index, *, devices=(0, 1)):
        return _native_parallel_shard('ivf_from_index', (cls, index, devices))

    def search(self, queries):
        # One native call (bindings/parallel_shard_native_door.mojo `ivf_search`).
        return _native_parallel_shard('ivf_search', (self, queries))

    def close(self):
        """Stop the worker processes and release the stored shards."""
        _native_parallel_shard('ivf_close', (self,))

    def __enter__(self):
        return _native_parallel_shard('ivf_enter', (self,))

    def __exit__(self, *exc):
        _native_parallel_shard('ivf_close', (self,))


_shard.register(distributed_ivf_class=DistributedIVFIndex)
