# Mojolearn 0.9.0: release evidence summary

Written by the release's record step from the files in this directory; nothing was run to write it. Every number below links to the file it comes from.

| | |
|---|---|
| version | 0.9.0 |
| tag | `v0.9.0` |
| frozen source commit | `87d64a5ac85b2e39daf0c1e794f1df2a0fe82baa` |
| release tooling commit | `a28876cfb965809021ece145122e48a7f264f509` |
| date | 2026-11-28 |
| published platforms | macos, linux, nvidia, amd, linux-meta |

## Soft failures (fix lanes owed)

| vendor | unit | reason |
|---|---|---|
| nvidia | runtime | runtime qualifier left no report at /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/gate-nvidia/16b7aafdf8b2fb7970b1-release-light-v1/runtime-nvidia/runtime-report.json |
| amd | runtime | runtime qualifier left no report at /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/gate-amd/15e33dccdc4f8db6eddf-release-light-v1/runtime-amd/runtime-report.json |
| nvidia | runtime | runtime qualifier status failed in /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/gate-nvidia/16b7aafdf8b2fb7970b1-release-light-v1/runtime-nvidia/runtime-report.json:  |
| testpypi | rehearsal/secondary | pip install mojolearn-core[anndata]==0.9.0 on manylinux_2_35_x86_64 py3.10: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_anndata_manylinux_2_35_x86_64_py3.10.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[anndata]==0.9.0 on manylinux_2_35_x86_64 py3.11: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_anndata_manylinux_2_35_x86_64_py3.11.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[anndata]==0.9.0 on manylinux_2_35_x86_64 py3.12: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_anndata_manylinux_2_35_x86_64_py3.12.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[anndata]==0.9.0 on manylinux_2_35_x86_64 py3.13: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_anndata_manylinux_2_35_x86_64_py3.13.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[anndata]==0.9.0 on manylinux_2_35_x86_64 py3.14: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_anndata_manylinux_2_35_x86_64_py3.14.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[medimage]==0.9.0 on manylinux_2_35_x86_64 py3.10: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_medimage_manylinux_2_35_x86_64_py3.10.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[medimage]==0.9.0 on manylinux_2_35_x86_64 py3.11: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_medimage_manylinux_2_35_x86_64_py3.11.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[medimage]==0.9.0 on manylinux_2_35_x86_64 py3.12: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_medimage_manylinux_2_35_x86_64_py3.12.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[medimage]==0.9.0 on manylinux_2_35_x86_64 py3.13: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_medimage_manylinux_2_35_x86_64_py3.13.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[medimage]==0.9.0 on manylinux_2_35_x86_64 py3.14: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_medimage_manylinux_2_35_x86_64_py3.14.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[numpy]==0.9.0 on manylinux_2_35_x86_64 py3.10: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_numpy_manylinux_2_35_x86_64_py3.10.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[numpy]==0.9.0 on manylinux_2_35_x86_64 py3.11: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_numpy_manylinux_2_35_x86_64_py3.11.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[numpy]==0.9.0 on manylinux_2_35_x86_64 py3.12: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_numpy_manylinux_2_35_x86_64_py3.12.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[numpy]==0.9.0 on manylinux_2_35_x86_64 py3.13: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_numpy_manylinux_2_35_x86_64_py3.13.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[numpy]==0.9.0 on manylinux_2_35_x86_64 py3.14: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_numpy_manylinux_2_35_x86_64_py3.14.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[torch]==0.9.0 on manylinux_2_35_x86_64 py3.10: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_torch_manylinux_2_35_x86_64_py3.10.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[torch]==0.9.0 on manylinux_2_35_x86_64 py3.11: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_torch_manylinux_2_35_x86_64_py3.11.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[torch]==0.9.0 on manylinux_2_35_x86_64 py3.12: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_torch_manylinux_2_35_x86_64_py3.12.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[torch]==0.9.0 on manylinux_2_35_x86_64 py3.13: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_torch_manylinux_2_35_x86_64_py3.13.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[torch]==0.9.0 on manylinux_2_35_x86_64 py3.14: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_torch_manylinux_2_35_x86_64_py3.14.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[verify]==0.9.0 on manylinux_2_35_x86_64 py3.10: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_verify_manylinux_2_35_x86_64_py3.10.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[verify]==0.9.0 on manylinux_2_35_x86_64 py3.11: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_verify_manylinux_2_35_x86_64_py3.11.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[verify]==0.9.0 on manylinux_2_35_x86_64 py3.12: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_verify_manylinux_2_35_x86_64_py3.12.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[verify]==0.9.0 on manylinux_2_35_x86_64 py3.13: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_verify_manylinux_2_35_x86_64_py3.13.log) |
| testpypi | rehearsal/secondary | pip install mojolearn-core[verify]==0.9.0 on manylinux_2_35_x86_64 py3.14: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_core_verify_manylinux_2_35_x86_64_py3.14.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[anndata]==0.9.0 on manylinux_2_35_x86_64 py3.10: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_anndata_manylinux_2_35_x86_64_py3.10.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[anndata]==0.9.0 on manylinux_2_35_x86_64 py3.11: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_anndata_manylinux_2_35_x86_64_py3.11.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[anndata]==0.9.0 on manylinux_2_35_x86_64 py3.12: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_anndata_manylinux_2_35_x86_64_py3.12.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[anndata]==0.9.0 on manylinux_2_35_x86_64 py3.13: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_anndata_manylinux_2_35_x86_64_py3.13.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[anndata]==0.9.0 on manylinux_2_35_x86_64 py3.14: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_anndata_manylinux_2_35_x86_64_py3.14.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[medimage]==0.9.0 on manylinux_2_35_x86_64 py3.10: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_medimage_manylinux_2_35_x86_64_py3.10.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[medimage]==0.9.0 on manylinux_2_35_x86_64 py3.11: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_medimage_manylinux_2_35_x86_64_py3.11.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[medimage]==0.9.0 on manylinux_2_35_x86_64 py3.12: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_medimage_manylinux_2_35_x86_64_py3.12.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[medimage]==0.9.0 on manylinux_2_35_x86_64 py3.13: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_medimage_manylinux_2_35_x86_64_py3.13.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[medimage]==0.9.0 on manylinux_2_35_x86_64 py3.14: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_medimage_manylinux_2_35_x86_64_py3.14.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[numpy]==0.9.0 on manylinux_2_35_x86_64 py3.10: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_numpy_manylinux_2_35_x86_64_py3.10.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[numpy]==0.9.0 on manylinux_2_35_x86_64 py3.11: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_numpy_manylinux_2_35_x86_64_py3.11.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[numpy]==0.9.0 on manylinux_2_35_x86_64 py3.12: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_numpy_manylinux_2_35_x86_64_py3.12.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[numpy]==0.9.0 on manylinux_2_35_x86_64 py3.13: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_numpy_manylinux_2_35_x86_64_py3.13.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[numpy]==0.9.0 on manylinux_2_35_x86_64 py3.14: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_numpy_manylinux_2_35_x86_64_py3.14.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[torch]==0.9.0 on manylinux_2_35_x86_64 py3.10: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_torch_manylinux_2_35_x86_64_py3.10.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[torch]==0.9.0 on manylinux_2_35_x86_64 py3.11: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_torch_manylinux_2_35_x86_64_py3.11.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[torch]==0.9.0 on manylinux_2_35_x86_64 py3.12: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_torch_manylinux_2_35_x86_64_py3.12.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[torch]==0.9.0 on manylinux_2_35_x86_64 py3.13: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_torch_manylinux_2_35_x86_64_py3.13.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[torch]==0.9.0 on manylinux_2_35_x86_64 py3.14: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_torch_manylinux_2_35_x86_64_py3.14.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[verify]==0.9.0 on manylinux_2_35_x86_64 py3.10: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_verify_manylinux_2_35_x86_64_py3.10.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[verify]==0.9.0 on manylinux_2_35_x86_64 py3.11: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_verify_manylinux_2_35_x86_64_py3.11.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[verify]==0.9.0 on manylinux_2_35_x86_64 py3.12: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_verify_manylinux_2_35_x86_64_py3.12.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[verify]==0.9.0 on manylinux_2_35_x86_64 py3.13: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_verify_manylinux_2_35_x86_64_py3.13.log) |
| testpypi | rehearsal/secondary | pip install mojolearn[verify]==0.9.0 on manylinux_2_35_x86_64 py3.14: pip could not resolve it (exit 1; /Users/andrewhendel/mojolearn-evidence/release/0.9.0/87d64a5ac85b/testpypi-rehearsal/resolve/mojolearn_verify_manylinux_2_35_x86_64_py3.14.log) |

## Identity columns

Each column installed the exact wheel files below (sha256 checked before install) and recorded the identity lanes whose code changed since the last good record; the other lanes' rows are reused.

| column | label | machine | driver | box | lanes run / reused | lane seconds | record seconds | start (UTC) | end (UTC) | run |
|---|---|---|---|---|---|---|---|---|---|---|
| NVIDIA native | `nvidia-l40s` | NVIDIA L40S, 46068 MiB, 595.112.07; AMD EPYC 7452 32-Core Processor; 128 cores | - | - | 1107 / ? | no record files here | - | - | - | ok |
| NVIDIA PTX | `nvidia-ptx-l40s-sm80` | NVIDIA L40S, 46068 MiB, 595.112.07; AMD EPYC 7452 32-Core Processor; 128 cores | - | - | 1107 / ? | no record files here | - | - | - | ok |
| AMD | `amd-mi325x` | GPU[0]		: Card Series: 		AMD Instinct Mi325X VF, GPU[0]		: Card SKU: 		M3250101; AMD EPYC 9575F 64-Core Processor; 20 cores | - | - | 1107 / ? | no record files here | - | - | - | ok |
| CPU | `cpu` | not recorded | - | - | 0 / 4428 | no record files here | - | - | - | ok |

Recorded from (wheel file and sha256, as each column installed it):

- NVIDIA native: `mojolearn_core-0.9.0-py3-none-manylinux_2_35_x86_64.whl c45b7237ea3e3355054c7e4f0fb05847e92c7d73d5840bcb41922125a8db07fa`; `mojolearn_nvidia-0.9.0-py3-none-manylinux_2_35_x86_64.whl 0af96a8ffbdd95a89fc5aacec44c5839c53ca0d2204cbd63a80bec937cb5421b`
- NVIDIA PTX: `mojolearn_core-0.9.0-py3-none-manylinux_2_35_x86_64.whl c45b7237ea3e3355054c7e4f0fb05847e92c7d73d5840bcb41922125a8db07fa`; `mojolearn_nvidia-0.9.0-py3-none-manylinux_2_35_x86_64.whl 0af96a8ffbdd95a89fc5aacec44c5839c53ca0d2204cbd63a80bec937cb5421b`
- AMD: `mojolearn_amd-0.9.0-py3-none-manylinux_2_35_x86_64.whl 898272b9e51652897b655664effcf4280272815478ee79d6c1cbca37251dfa1e`; `mojolearn_core-0.9.0-py3-none-manylinux_2_35_x86_64.whl c45b7237ea3e3355054c7e4f0fb05847e92c7d73d5840bcb41922125a8db07fa`
- CPU: `mojolearn_core-0.9.0-py3-none-manylinux_2_35_x86_64.whl c45b7237ea3e3355054c7e4f0fb05847e92c7d73d5840bcb41922125a8db07fa`

Sources: [`identity/amd-identity-wheels.json`](identity/amd-identity-wheels.json), [`identity/apple-identity-wheels.json`](identity/apple-identity-wheels.json), [`identity/cpu-identity-wheels.json`](identity/cpu-identity-wheels.json), [`identity/nvidia-identity-wheels.json`](identity/nvidia-identity-wheels.json).

## Admission

All columns agree: **no** (864 part(s) not on every column)

- admitted at commit `99928525fe5c5719c3379c62ec9afdda32c60b3f`, table sha256 `ed9998afb35ea05aebf757064a8a0c13ec1785e532b2ebce6c52440a7fa1bc39` ([`identity/admitted.json`](identity/admitted.json))
- shipped table `99928525fe5c5719c3379c62ec9afdda32c60b3f:python/mojolearn/verify_reference/table.json`, sha256 `ed9998afb35ea05aebf757064a8a0c13ec1785e532b2ebce6c52440a7fa1bc39`: 22412 parts, 21548 equal on every column, 0 PTX-divergent ([`identity/table-summary.json`](identity/table-summary.json))
- table columns: `amd` 1097 lanes, 22268 parts; `apple` 1097 lanes, 22268 parts; `cpu` 1070 lanes, 21692 parts; `nvidia` 1097 lanes, 22268 parts; `ptx` 1097 lanes, 22268 parts

## Wheels

| platform | file | sha256 | published |
|---|---|---|---|
| amd | `mojolearn_amd-0.9.0-py3-none-manylinux_2_35_x86_64.whl` | `898272b9e51652897b655664effcf4280272815478ee79d6c1cbca37251dfa1e` | yes |
| linux | `mojolearn_core-0.9.0-py3-none-manylinux_2_35_x86_64.whl` | `c45b7237ea3e3355054c7e4f0fb05847e92c7d73d5840bcb41922125a8db07fa` | yes |
| linux-meta | `mojolearn-0.9.0-py3-none-manylinux_2_35_x86_64.whl` | `8e57821e5ebda4a7e65c946dd97253cdd16f4214753c68d9e437979798fd222a` | yes |
| macos | `mojolearn-0.9.0-py3-none-macosx_26_0_arm64.whl` | `a805f7b8f823e427afe5c774f2a4baf4865eec25ecc6c6f98b34d72d9dfe7f6d` | yes |
| nvidia | `mojolearn_nvidia-0.9.0-py3-none-manylinux_2_35_x86_64.whl` | `0af96a8ffbdd95a89fc5aacec44c5839c53ca0d2204cbd63a80bec937cb5421b` | yes |

Per-platform manifests and file admissions: [`alpha-manifest-amd.json`](alpha-manifest-amd.json), [`alpha-manifest-linux-meta.json`](alpha-manifest-linux-meta.json), [`alpha-manifest-linux.json`](alpha-manifest-linux.json), [`alpha-manifest-macos.json`](alpha-manifest-macos.json), [`alpha-manifest-nvidia.json`](alpha-manifest-nvidia.json), [`file-admission-amd.json`](file-admission-amd.json), [`file-admission-linux-meta.json`](file-admission-linux-meta.json), [`file-admission-linux.json`](file-admission-linux.json), [`file-admission-macos.json`](file-admission-macos.json), [`file-admission-nvidia.json`](file-admission-nvidia.json).

## Published checks

- published-check: **FAIL: failed**: verify-quick ([`publish/published-check.json`](publish/published-check.json))

## Device checks

- amd multi-GPU check: **PASS**, 15 of 15 lanes MATCH across device counts [1, 2, 3] ([`gates/amd/shardcheck.json`](gates/amd/shardcheck.json))
- amd measurement smoke: **PASS**, 757 passed, 0 unsupported, 0 failed of 757 recipes ([`gates/amd/measuresmoke.json`](gates/amd/measuresmoke.json))
- nvidia multi-GPU check: **PASS**, 15 of 15 lanes MATCH across device counts [1, 2, 3] ([`gates/nvidia/shardcheck.json`](gates/nvidia/shardcheck.json))
- nvidia measurement smoke: **PASS**, 757 passed, 0 unsupported, 0 failed of 757 recipes ([`gates/nvidia/measuresmoke.json`](gates/nvidia/measuresmoke.json))
- every other check's verdict: [`checks/rehearsal.json`](checks/rehearsal.json), [`compile/bindings.json`](compile/bindings.json), [`compile/cross-compile.json`](compile/cross-compile.json), [`gates/amd/box-facts.json`](gates/amd/box-facts.json), [`gates/amd/check-units.json`](gates/amd/check-units.json), [`gates/amd/job-status.json`](gates/amd/job-status.json), [`gates/amd/runtime-report.json`](gates/amd/runtime-report.json), [`gates/apple/adapter-smoke.json`](gates/apple/adapter-smoke.json), [`gates/apple/runtime-report.json`](gates/apple/runtime-report.json), [`gates/cpu/checks.json`](gates/cpu/checks.json), [`gates/nvidia/box-facts.json`](gates/nvidia/box-facts.json), [`gates/nvidia/check-units.json`](gates/nvidia/check-units.json), [`gates/nvidia/job-status.json`](gates/nvidia/job-status.json), [`gates/nvidia/runtime-report.json`](gates/nvidia/runtime-report.json), [`publish/finish-line.json`](publish/finish-line.json), [`publish/published-check.json`](publish/published-check.json), [`publish/testpypi-rehearsal.json`](publish/testpypi-rehearsal.json)

## Check it on your own machine

    pip install "mojolearn[verify]==0.9.0"
    python -m mojolearn verify

The wheel ships the admitted reference table above; `verify` runs every applicable routine lane on your machine in `identical` mode and checks its output hashes against that table (`--quick` for representative checks in seconds to minutes; see the user guide, Verify on your hardware).

## Where the time went

Seconds each unit recorded for itself; the previous release's for the same unit next to it.

Release steps, longest first (26076 s in all):

| step | seconds | 0.8.66 | change |
|---|---|---|---|
| gate-nvidia | 8150.3 | 8091.5 | +58.8 (+1%) |
| linux-wait | 6183.2 | 1.6 | +6181.6 (+386350%) |
| gate-amd | 3616.6 | 2565.7 | +1050.9 (+41%) |
| identity-cpu | 1744.6 | 1346.3 | +398.3 (+30%) |
| testpypi-rehearsal | 1462.5 | 2586.7 | -1124.2 (-43%) |
| boxes-down | 1159.6 | 262.7 | +896.9 (+341%) |
| identity-admit | 1117.0 | 98.7 | +1018.3 (+1032%) |
| macos-build | 583.4 | 308.3 | +275.1 (+89%) |
| gate-boxes | 258.3 | 1075.9 | -817.6 (-76%) |
| linux-pack | 228.3 | 91.5 | +136.8 (+150%) |
| publish-macos | 221.2 | 179.4 | +41.8 (+23%) |
| publish-nvidia | 217.3 | 164.3 | +53.0 (+32%) |
| publish-amd | 209.7 | 158.2 | +51.5 (+33%) |
| linux-builds | 199.1 | 31.6 | +167.5 (+530%) |
| publish-core-linux | 197.7 | 160.2 | +37.5 (+23%) |
| publish-meta-linux | 166.2 | 198.7 | -32.5 (-16%) |
| rehearsal | 140.4 | 8.5 | +131.9 (+1552%) |
| reuse-plan | 116.7 | 91.8 | +24.9 (+27%) |
| finish-line | 85.4 | 41.5 | +43.9 (+106%) |
| gate-apple | 11.8 | 1740.9 | -1729.1 (-99%) |
| identity-at-freeze | 6.1 | 0.9 | +5.2 (+578%) |
| box-stock | 0.1 | - | - |
| cross-compile | 0.0 | 2253.7 | -2253.7 (-100%) |
| freeze-changelog | 0.0 | 0.0 | +0.0 |
| freeze-commit | 0.0 | 0.0 | +0.0 |
| freeze-docs-facts | 0.0 | 0.0 | +0.0 |
| freeze-version | 0.0 | 0.0 | +0.0 |
| gpu-column-amd | 0.0 | 0.0 | +0.0 |
| gpu-column-nvidia | 0.0 | 0.0 | +0.0 |
| gpu-column-nvidia-hopper | 0.0 | 0.0 | +0.0 |
| linux-assemble | 0.0 | 0.0 | +0.0 |
| macos-smoke | 0.0 | 0.0 | +0.0 |
| published | 0.0 | - | - |
| readiness | 0.0 | 0.0 | +0.0 |
| record | 0.0 | - | - |

Longest path (each step started when the one before it on the path ended; start = end - seconds), 12h 04m 14s from first start to last end:

- identity-at-freeze: 2026-12-02T10:13:00Z to 2026-12-02T10:13:07Z, 0m 06s
- rehearsal: 2026-12-02T10:13:06Z to 2026-12-02T10:15:27Z, 2m 20s
- reuse-plan: 2026-12-02T10:15:27Z to 2026-12-02T10:17:24Z, 1m 57s
- linux-builds: 2026-12-02T10:17:23Z to 2026-12-02T10:20:43Z, 3m 19s
- linux-wait: 2026-12-02T10:20:42Z to 2026-12-02T12:03:46Z, 1h 43m 03s
- linux-pack: 2026-12-02T12:03:46Z to 2026-12-02T12:07:35Z, 3m 48s
- identity-cpu: 2026-12-02T12:07:34Z to 2026-12-02T12:36:39Z, 29m 05s
- gate-boxes: 2026-12-02T12:36:39Z to 2026-12-02T12:40:58Z, 4m 18s
- gate-nvidia: 2026-12-02T12:40:57Z to 2026-12-02T14:56:48Z, 2h 15m 50s
- boxes-down: 2026-12-02T14:56:48Z to 2026-12-02T15:16:08Z, 19m 20s
- identity-admit: 2026-12-02T20:25:12Z to 2026-12-02T20:43:49Z, 18m 37s, after 5h 09m 04s idle
- testpypi-rehearsal: 2026-12-02T20:43:49Z to 2026-12-02T21:08:12Z, 24m 22s
- publish-core-linux: 2026-12-02T21:08:11Z to 2026-12-02T21:11:29Z, 3m 18s
- publish-nvidia: 2026-12-02T21:11:29Z to 2026-12-02T21:15:07Z, 3m 37s
- publish-amd: 2026-12-02T21:15:06Z to 2026-12-02T21:18:36Z, 3m 30s
- publish-meta-linux: 2026-12-02T21:18:36Z to 2026-12-02T21:21:23Z, 2m 46s
- publish-macos: 2026-12-02T21:21:22Z to 2026-12-02T21:25:04Z, 3m 41s
- finish-line: 2026-12-02T21:25:03Z to 2026-12-02T21:26:29Z, 1m 25s
- gate-apple: 2026-12-02T22:17:03Z to 2026-12-02T22:17:15Z, 0m 12s, after 50m 34s idle

Slowest build groups (compile cache provenance; the longest build of each binding):

| where | binding | seconds | 0.8.66 | change |
|---|---|---|---|---|
| cuda-sm_80 | `_mojolearn_native_sequence.so` | 524.1 | new | - |
| hip-gfx942 | `_mojolearn_native_sequence.so` | 509.8 | new | - |
| cuda-sm_89 | `_mojolearn_native_sequence.so` | 437.3 | new | - |
| cuda-sm_80 | `_mojolearn_native_cluster.so` | 378.3 | new | - |
| hip-gfx942 | `_mojolearn_native_trees.so` | 360.2 | new | - |
| cuda-sm_89 | `_mojolearn_native_trees.so` | 292.9 | new | - |
| hip-gfx942 | `_mojolearn_native_cluster.so` | 291.4 | new | - |
| cuda-sm_89 | `_mojolearn_native_cluster.so` | 288.7 | new | - |

Linux leg wall seconds: cuda-sm_80 5817 (0.8.66 5217); cuda-sm_89 6122 (0.8.66 5253); hip-gfx942 6102 (0.8.66 5513)

## Full logs and records

Kept outside git; `manifest.json` lists each by path or R2 key with its sha256.

- wheel amd: `~/mojolearn-evidence/release/0.9.0/87d64a5ac85b/linux/final/mojolearn_amd-0.9.0-py3-none-manylinux_2_35_x86_64.whl`
- wheel linux: `~/mojolearn-evidence/release/0.9.0/87d64a5ac85b/linux/final/mojolearn_core-0.9.0-py3-none-manylinux_2_35_x86_64.whl`
- wheel linux-meta: `~/mojolearn-evidence/release/0.9.0/87d64a5ac85b/linux/final/mojolearn-0.9.0-py3-none-manylinux_2_35_x86_64.whl`
- 16 more in `manifest.json` (references)
