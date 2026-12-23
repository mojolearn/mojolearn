# Support matrix

What Mojolearn {{release}} supports: platforms, Python versions, devices and numeric modes. Release notes
are in [Release notes](../community/release_notes.md).
`mojolearn doctor` reports what the installed wheel supports on your machine.

## Platforms and wheels

| Platform | Packages | GPU backend | GPU architectures | CPU |
|---|---|---|---|---|
| macOS {{macos_minimum}} or later, arm64 | `mojolearn` | Apple Metal | Apple silicon, built at the M1 instruction-set floor | Apple silicon |
| Linux x86-64 | `mojolearn-core` plus `mojolearn-nvidia` and `mojolearn-amd` (`pip install mojolearn` installs all three) | NVIDIA CUDA, AMD HIP | CUDA native {{nvidia_arches}} and `sm_80` PTX, HIP {{amd_arches}} | x86-64 |

Both platforms carry the CPU library, so both train and predict on a machine with no GPU.

NVIDIA needs only the driver (`libcuda`); no CUDA toolkit is required. AMD needs the `amdgpu` driver and
the ROCm HIP runtime (ROCm 6 or 7).

The NVIDIA package carries native {{nvidia_arches}} code and `sm_80` PTX.
The loader prefers compatible native code. On other NVIDIA GPUs with compute
capability 8.0 or later, including A100 and H100, the driver compiles the bundled
PTX. AMD GPUs require an exact architecture match.

The GPU libraries ship compressed, one archive per vendor, and the files of the library chosen for your GPU are
unpacked the first time it is loaded; see [Install](../install.md#the-gpu-libraries).

## Python versions

CPython 3.10, 3.11, 3.12, 3.13 and 3.14, on both platforms.

## Supported devices

| Vendor | Device | Architecture | Backend |
|---|---|---|---|
| Apple | M4 | Apple silicon | Metal |
| NVIDIA | RTX 4090 | `sm_89` | CUDA |
| NVIDIA | L40S | `sm_89` | CUDA |
| AMD | Instinct MI325X | `gfx942` | HIP |
| AMD | Instinct MI300X | `gfx942` | HIP |
| CPU | x86-64 (Linux) | x86-64 | CPU library |
| CPU | Apple silicon (macOS) | arm64 | CPU library |

Other GPUs of a carried architecture (for example the L40, L4 and RTX 6000 Ada on `sm_89`) load the
same code. [`verify`](../user_guide/verify.md) checks an install on any of them.

## Numeric modes

| Mode | Contract |
|---|---|
| `identical` | The default. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. |
| `fast` | Opt-in mode for throughput. Results can vary across runs and devices. |

`fast` runs on a GPU whose wheel carries fast kernels for the selected family: on Apple, NVIDIA and AMD
GPUs, gradient boosting, forests, the classical families and the neural blocks; on Apple GPUs also the
byte-level language model and `CausalLM`, which run `identical` only on NVIDIA and AMD. `device="cpu"` runs
`identical`, and a CPU-only Linux install answers `fast` with the identical kernels. See
[Numeric modes](../user_guide/numeric_modes.md).

Options refused only to keep the same-bits guarantee are refused in `identical` mode. `fast` accepts them
wherever it has a kernel, including the multi-GPU drivers for k-means, Gaussian mixtures, DBSCAN, IsolationForest,
nearest neighbors (including reference-sharded and distributed IVF search), logistic regression, Gaussian processes,
resampling, scalers, forecasting, Gram matrices, least-squares QR, Cholesky, hierarchical clustering, gradient
boosting, forest prediction, UMAP transforms, and distributed or partitioned training programs. In `fast`, training
device arrays, device-resident optimizer parameters, MLP inference sessions and byte-level language-model training
run on every GPU. A multi-GPU request that `fast` has no kernel for (coordinate descent, SVM kernels) raises an
error that says so; it never runs on one device instead.

## The CPU surface

On a CPU-only install, `fit` trains on the CPU for every estimator with a CPU binding and refuses by name
otherwise, and saved models predict on the CPU. Every CPU binding is checked bit for bit against the
recorded GPU results. See [Devices and the CPU](../user_guide/devices.md) and
[Saving and loading models](../user_guide/saving_models.md).

## Checking an install

`python -m mojolearn verify` checks your installed package against the shipped reference results. See
[Verify](../user_guide/verify.md).
