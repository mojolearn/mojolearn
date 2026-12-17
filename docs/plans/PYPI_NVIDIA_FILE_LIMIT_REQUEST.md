# PyPI file-size limit request for `mojolearn-nvidia` (draft, 2026-12-17)

Status: NOT FILED (Andrew files it; nothing is sent by an agent). `packaging/pypi_limits.json` keeps 262144000 until PyPI grants it.

## Why

The 0.9.1 release build (cpc1-0020, 91696e0857) packs 378 MB. Dropping the second copy of the `fast` libraries and stripping
symbol tables (lane w444) brings it to about 281 MB. The limit is 262 MB.

## What to do

Open https://github.com/pypi/support, "File size limit request", from the account that manages the Mojolearn organization.

**Project:** mojolearn-nvidia (https://pypi.org/project/mojolearn-nvidia/)

**Size requested:** 400 MiB per file (now 250 MiB, pypi/support#12539 and #12675).

**Which indexes:** PyPI and TestPyPI.

**Reasons:** Mojolearn is an open-source (Apache-2.0) machine-learning library written in Mojo. This wheel holds its compiled
NVIDIA code: about 9,000 GPU kernel modules in three sets (precompiled for recent GPUs, a portable form for older ones, and the
faster non-reproducible mode). From 0.9.1 the whole library runs in compiled code, so every algorithm's kernels ship here, and
the next release is about 281 MB compressed. We ship each set once, strip symbol tables, keep the CPU code and the AMD code in
separate packages, and check every wheel against its limit when it is built. We ask for room for the algorithms added over the
next releases.
