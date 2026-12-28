# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One native resident handle; an Arc lease keeps active queries alive."""
from cluster.kmeans_variants_api import KMeansVariantsDriver


@fieldwise_init
struct VariantsResidentState(Movable):
    var driver: KMeansVariantsDriver
    var handle: Int

    def __deinit__(deinit self):
        if self.handle >= 0:
            try:
                self.driver.release(self.handle)
            except:
                pass  # Existing resident teardown is quiet.
