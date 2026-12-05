# SPDX-License-Identifier: Apache-2.0
"""KDE admission/packing and lifetime pins around a Python-free native driver."""
from std.python import Python, PythonObject
from providers.python.neural_descriptor_pyapi_door import NeuralDescriptorProvider, neural_descriptor_connect_once
from core.kde_native_api import KDE_NATIVE_ABI, KDE_NATIVE_COUNT, KDE_CAPABILITIES, KDENativeDriver


struct KDEConnection(Movable):
    var provider: PythonObject
    var driver: KDENativeDriver
    var capabilities: Int

    def __init__(out self, binding: PythonObject) raises:
        self.provider = neural_descriptor_connect_once(binding, "kde_native_api_v1", String(KDE_NATIVE_ABI), KDE_NATIVE_COUNT)
        self.driver = KDENativeDriver(self.provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
        self.capabilities = self.driver.metadata(KDE_CAPABILITIES)


# TOMBSTONE: `KDEResidentOwner` (KernelDensity's `_resident` field owner: the resident fit handle with its image
# and source pins) and `kde_resident_owner_pins` (its native registry inspector) deleted by lane typed-core-L4
# wave 5b: nothing constructs it since wave 5 (c42eafa207: the resident fit is the held density member state's,
# dbscan/density_member.mojo `_kde_scores_rows`); its registration in bindings/_mojolearn_runtime_cluster_host.mojo
# went with it. Whole-repo rg: no other reference. Recoverable at 3c4d28cae2.


def kde_owner_admit(value: PythonObject) raises:
    """The `_resident` field's admission: no native owner type exists any more (see the tombstone above), so
    anything but None there is a value Mojolearn never wrote (a user's tuple, a provider object) and is refused
    with the old words, as before, without being read."""
    if value is not None:
        raise Error("TypeError: KDE resident state requires its native owner")


# TOMBSTONE: `kde_run_query`, `kde_run_resident` (the public door's host and resident score runs) deleted by lane
# typed-core-L4 wave 5: KernelDensity's queries run in the density member (dbscan/density_member.mojo
# `_kde_scores_rows`, the same query and resident-query requests). Whole-repo rg: no caller left. Recoverable at
# the parent of the commit that removed them.
