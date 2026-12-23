# Install

The quickest route is the [install picker](https://mojolearn.org/get-started), which gives the command
for your platform and GPU. This page has the details.

## Requirements

| | |
|---|---|
| Python | CPython 3.10, 3.11, 3.12, 3.13 and 3.14 |
| macOS | macOS {{macos_minimum}} or later on Apple silicon (arm64). One wheel with Apple Metal GPU support and CPU support. |
| Linux | x86-64. `mojolearn-core` plus the `mojolearn-nvidia` and `mojolearn-amd` GPU packages. |

## pip

```sh
pip install mojolearn
```

On Linux x86-64, this installs `mojolearn-core` with `mojolearn-nvidia` and `mojolearn-amd`, and
Mojolearn selects the backend for the GPU it finds. To install one vendor only:

```sh
pip install mojolearn-nvidia   # mojolearn-core + NVIDIA
pip install mojolearn-amd      # mojolearn-core + AMD
```

`mojolearn-core` has no macOS wheel; on a Mac, `pip install mojolearn`. Both platforms also train and
predict on the CPU (see [Devices and the CPU](user_guide/devices.md)).

The `numpy` extra adds NumPy without changing any numerical implementation:

```sh
pip install "mojolearn[numpy]"    # NumPy-backed conveniences (ANN filtering, TSNE, sequence APIs)
```

A plain `pip install mojolearn` is NumPy-free; APIs that need NumPy say so and name the install command.

The `torch` extra installs PyTorch for
[`run_torch`](user_guide/framework_adapters.md):

```sh
pip install "mojolearn[torch]"
```

One more extra installs the libraries of the AnnData and MuData front-ends, which ship in every wheel:

```sh
pip install "mojolearn[anndata]"    # anndata and mudata, for the AnnData and MuData front-ends
```

See [AnnData](user_guide/anndata.md) and [MuData](user_guide/mudata.md). NIfTI and DICOM files are read and written
by the core itself and need no extra ([Medical images](user_guide/medical_images.md)).

The MAX converter (`mojolearn.adapters.max`) needs MAX itself, `pip install max`; see
[the adapters guide](user_guide/framework_adapters.md#train-on-max-data).

## GPU architectures in this release

Device code is architecture specific. A GPU architecture the release does not carry needs a source
build; without one, `identical` runs on the CPU library, and `mojolearn.column()` says so.

| Vendor | Package | Architectures | Examples |
|---|---|---|---|
| Apple | `mojolearn` (macOS) | Apple silicon, built at the M1 instruction-set floor | M1 to M4 families |
| NVIDIA | `mojolearn-nvidia` | {{nvidia_arches}} | {{nvidia_examples}} |
| AMD | `mojolearn-amd` | {{amd_arches}} (exact match required) | {{amd_examples}} |

NVIDIA needs only the driver (`libcuda`); no CUDA toolkit is required. AMD needs the `amdgpu` driver
and the ROCm HIP runtime (`libamdhip64`, ROCm 6 or 7). The `torch` extra on AMD installs PyTorch's ROCm
build, which needs ROCm 7. To use PyTorch and Mojolearn in one process on AMD, import Mojolearn first;
see [the adapters guide](user_guide/framework_adapters.md#install) for the other order.

(metal-on-macos)=
### Apple GPUs and the macOS version

The Metal library needs macOS {{macos_minimum}} or later. Which library to use is decided once, when Mojolearn is
loaded: it compares the macOS version and runs one small kernel on the GPU. On an older macOS, or when Metal cannot run
the kernel, Mojolearn uses the CPU library and says so in one `RuntimeWarning` with the macOS it found, the minimum and
the reason. The CPU library returns the same `identical` bits.

To decide yourself, set `MOJOLEARN_LIB_NAME` before loading Mojolearn:

| `MOJOLEARN_LIB_NAME` | Effect |
|---|---|
| `mojolearn_core` | the CPU library, with no message |
| `mojolearn_core_metal_identical` or `mojolearn_core_metal_fast` | the Metal library; an error with the reason where it cannot run |

The same rule holds in every [language package](user_guide/language_packages.md).

(the-gpu-libraries)=
## The GPU libraries are unpacked at first use

The GPU libraries of each vendor ship compressed in one file. The first time a GPU library is loaded, its files
are unpacked: only those of the library chosen for your GPU and mode, not those built for other GPUs. This takes a
few seconds and needs disk space for the unpacked libraries; later imports only check that they are there. The CPU
library is never packed. Every unpacked file is checked against the digest the package records, and several
processes starting at once unpack them only once.

Where they are unpacked:

- into the package's own `lib/` directory when it is writable; `pip uninstall` removes them with the package;
- otherwise into a per-user cache, `~/.cache/mojolearn` on Linux (`$XDG_CACHE_HOME/mojolearn` when that is set) or
  `~/Library/Caches/mojolearn` on macOS; `pip uninstall` leaves this one directory, which you can delete at any time;
- when there is no home directory to write, into a directory of your user alone under the system's temporary
  directory;
- into `MOJOLEARN_UNPACK_DIR` instead, when you set it.

For a read-only installation or a container image, unpack them once ahead of time:

```sh
mojolearn unpack                                   # every GPU library, into the package or the per-user cache
mojolearn unpack --library mojolearn_core_sm_80_identical   # only this library and what it needs
mojolearn unpack --dir /opt/mojolearn-libs         # then set MOJOLEARN_UNPACK_DIR=/opt/mojolearn-libs
mojolearn unpack --check                           # also re-read every unpacked file
```

Unpacking needs Python's `lzma` module, which the python.org, conda, Homebrew and Linux distribution builds of
Python include. The library archives for the other languages carry every library unpacked.

## Check your machine

```sh
mojolearn doctor
python -m mojolearn verify --quick
```

`mojolearn doctor` reports what the installed wheel supports on this machine. `verify` checks the
installed package against the reference bits recorded for this release; see
[Verify on your hardware](user_guide/verify.md).

(from-source)=
## From source

A source build compiles Mojolearn's core library for one column: the CPU, or one GPU target (`metal`, `sm_80`,
`sm_89` or `gfx942`) in one numeric mode. Building needs the Mojo toolchain, which the repository's `pixi`
environment provides:

```sh
git clone https://github.com/mojolearn/mojolearn
cd mojolearn
pixi run probe                                        # reports the toolchain and the device it finds
pixi run capi-build                                   # the CPU library
pixi run capi-build --target sm_89 --mode identical   # one GPU target and mode
```

The repository's [CONTRIBUTING](https://github.com/mojolearn/mojolearn/blob/main/CONTRIBUTING.md) guide
describes the build tasks. Check a source build's results with `verify`.
