# Install

The quickest route is the [install picker](https://mojolearn.org/get-started), which gives the command
for your platform and GPU. This page has the details.

## Requirements

| | |
|---|---|
| Python | CPython 3.10, 3.11, 3.12, 3.13 and 3.14 |
| macOS | Apple silicon (arm64). One wheel with Apple Metal GPU support and CPU support. |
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

Optional extras add NumPy without changing any numerical implementation:

```sh
pip install "mojolearn[verify]"   # NumPy for verification fixtures
pip install "mojolearn[numpy]"    # NumPy-backed conveniences (ANN filtering, TSNE, sequence APIs)
```

A plain `pip install mojolearn` is NumPy-free; APIs that need NumPy say so and name the install command.

The `torch` extra installs PyTorch for
[`run_torch`](user_guide/framework_adapters.md):

```sh
pip install "mojolearn[torch]"
```

Two more extras install the readers of optional front-ends, which ship in every wheel:

```sh
pip install "mojolearn[anndata]"    # anndata and mudata, for the AnnData and MuData front-ends
pip install "mojolearn[medimage]"   # nibabel and pydicom, for NIfTI and DICOM files
```

See [AnnData](user_guide/anndata.md), [MuData](user_guide/mudata.md) and
[Medical images](user_guide/medical_images.md).

The MAX converter (`mojolearn.adapters.max`) needs MAX itself, `pip install max`; see
[the adapters guide](user_guide/framework_adapters.md#train-on-max-data).

## GPU architectures in this release

Device code is architecture specific. A GPU architecture the release does not carry needs a source
build; Mojolearn never substitutes the CPU for a GPU it cannot serve.

| Vendor | Package | Architectures | Examples |
|---|---|---|---|
| Apple | `mojolearn` (macOS) | Apple silicon, built at the M1 instruction-set floor | M1 to M4 families |
| NVIDIA | `mojolearn-nvidia` | {{nvidia_arches}} | {{nvidia_examples}} |
| AMD | `mojolearn-amd` | {{amd_arches}} (exact match required) | {{amd_examples}} |

NVIDIA needs only the driver (`libcuda`); no CUDA toolkit is required. AMD needs the `amdgpu` driver
and the ROCm HIP runtime (`libamdhip64`, ROCm 6 or 7). The `torch` extra on AMD installs PyTorch's ROCm
build, which needs ROCm 7. To use PyTorch and Mojolearn in one process on AMD, import Mojolearn first;
see [the adapters guide](user_guide/framework_adapters.md#install) for the other order.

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
