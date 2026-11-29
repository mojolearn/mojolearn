# PyPI file-size limit request for `mojolearn-core` (draft, 2026-11-28)

Status: FILED 2026-11-29 as pypi/support#13350 (text: the issue; core 42.5 MiB at 0.8.66, 82.5 MiB at the
681314a2cc build). `packaging/pypi_limits.json` keeps `mojolearn-core` at PyPI's 100 MiB default until PyPI
closes the request with a grant; only then is its `file_bytes` set to 262144000 with the grant date and the issue
number (the file's own `_doc`). Until then a measurement build (`tools/release.py candidate`) packs an over-limit
core with a WARNING and records it in its `candidate.json` (`over_pypi_limit`); a release refuses it at pack time.

## What to do (Andrew)

1. Open https://github.com/pypi/support, choose the "File size limit request" issue template, and file it from the
   account that manages the Mojolearn organization on PyPI (the organization owns `mojolearn-core`, as it owns
   `mojolearn-nvidia` and `mojolearn-amd`, whose 250 MiB grants are pypi/support#12539 and #12675).
2. Paste the text below into the template's fields (project name, size requested, reasons).
3. When PyPI grants it, set `projects["mojolearn-core"]` in `packaging/pypi_limits.json` to
   `{"file_bytes": 262144000, "granted": "<date>", "issues": ["pypi/support#<n>"]}` and update
   `tools/test_pypi_limits.py`'s `mojolearn-core` assertion to 250 MiB in the same commit.

## Request text

**Project:** mojolearn-core (https://pypi.org/project/mojolearn-core/)

**Size of the release:** 250 MiB per file (the same limit PyPI granted to our two GPU packages, `mojolearn-nvidia`
and `mojolearn-amd`, in pypi/support#12539 and pypi/support#12675).

**Which indexes:** PyPI (and TestPyPI, which we use to rehearse every release before uploading to PyPI).

**Reasons for the request:**

Mojolearn is an open-source (Apache-2.0) machine-learning library written in Mojo, with a scikit-learn style Python
API (https://github.com/mojolearn/mojolearn). Its headline property is that in `identical` mode it returns the same
bits on Apple, NVIDIA and AMD GPUs. The Python package only connects users to compiled native code, so every
estimator ships as a precompiled extension module.

`mojolearn-core` is the Linux package every GPU package depends on (the macOS wheel, with the Apple GPU code, is the
separate `mojolearn` project, already at 250 MiB in pypi/support#12773). One wheel carries:

- the compiled host bindings shared by every vendor: the native entry points of every estimator, transformer and
  neural model, the input admission and output packing, and the CPU implementations that produce the CPU reference
  column of our cross-vendor verification;
- the shared native runtime libraries those bindings load, placed once so the NVIDIA and AMD packages carry only
  their device code;
- the verification fixtures and records behind `python -m mojolearn verify`, which lets a user check the bitwise
  guarantee on their own hardware.

The GPU device code is already split out into `mojolearn-nvidia` and `mojolearn-amd`, which depend on the core at the
exact same version; nothing in the core is duplicated in them, and no file is in two wheels.

Current size and growth: the core wheel grew from 70.3 MiB to 81.4 MiB compressed over two days of development
builds in November 2026. The release
now in preparation adds eight more compiled binding groups (new estimator families and the native boundary for
existing ones) and is expected to be at or above the 100 MiB default. Each binding group adds a few MiB, and the
library keeps adding algorithms, so we are asking for the same headroom as our GPU packages rather than a small
increment that we would outgrow within a few releases.

What we already do to keep it small: the device code lives in the per-vendor packages; the shared runtime is stored
once; directory entries are stripped from every wheel; and our packer checks every wheel against
its PyPI limit at build time and refuses to release one over it.

Release cadence and project size: we publish one version at a time after a full cross-vendor verification, so
uploads are infrequent. The project holds about 0.3 GiB today, well inside the 10 GiB project default; we are not
asking for a project-size increase for `mojolearn-core` now.

Thank you for maintaining PyPI.
