# The MATLAB toolbox file: File Exchange and the Add-On Explorer

A MATLAB user installs Mojolearn from one toolbox file, `mojolearn-<v>.mltbx`: the `mojolearn` package, its MEX gateway
prebuilt for Linux x86-64 (`.mexa64`) and macOS on Apple silicon (`.mexmaca64`), and the CPU library of each of those
platforms. Nothing is compiled by the user and nothing is downloaded at first use. File Exchange, connected to this
repository's GitHub Releases, offers the `.mltbx` attached to a release as the download; without one it offers the zip
of the whole repository.

## What the release makes

| file | made by | where |
|---|---|---|
| `mojolearn-<v>.mltbx` | `.github/workflows/matlab-toolbox.yml` (free GitHub runners, MATLAB from `matlab-actions/setup-matlab`), with `matlab/package_toolbox.m` | the run's artifact `mltbx` (with `MLTBX-SHA256SUMS`) |
| the `install mltbx` row | the same run's artifact `mltbx-result`, written by `tools/ops/verdict_table.py install --unit mltbx` | `docs/tests/latest/verdicts-install.tsv`, beside the languages' and brew's rows; the publish gate requires it |

The workflow takes the two core native archives (`docs/release/HOMEBREW.md`) from the candidate prerelease, checks
them against `NATIVE-SHA256SUMS`, and on each platform: runs the MATLAB adapter's tests on real MATLAB
(`matlab/mojolearn/tests/run_stub_forms.m`, the forms test GNU Octave runs), builds the MEX with MATLAB's `mex` against
the archive's header (`build_mojolearn('-relocatable')`), packages the toolbox, installs it into a clean MATLAB
(`matlab.addons.install`; no `MOJOLEARN_*` variable, nothing of the checkout on the path) and runs one fit and one
predict over the toolbox's own library (`matlab/install_check/toolbox_check.m`, then `install_check.m`).

- What the toolbox holds: `+mojolearn/` with the two MEX files, `lib/glnxa64/` and `lib/maca64/` (each the core
  archive's `lib/` byte for byte, less the GPU libraries: the Metal ones on macOS), `LICENSE`, `NOTICE` and
  `mojolearn_getting_started.m`. No test, build script, C source or other language.
- How it finds its library: when `MOJOLEARN_LIB_DIR` is not set, the package sets it to the toolbox's
  `lib/<computer('arch')>/` once per session (`+mojolearn/Model.m` `toolbox_library`). A GPU user unpacks the release's
  native archives (the core archive, and on Linux the NVIDIA or AMD archive over it) and sets `MOJOLEARN_LIB_DIR` to
  their `lib/`; the variables keep winning, as in a checkout.
- Its minimum MATLAB release is the release that built the MEX files (input `matlab_release`, R2023b by default: the
  first MATLAB native on Apple silicon). The package's own code needs R2018b (`matlab/package_toolbox.m` says why).
- Its identifier is fixed in `matlab/package_toolbox.m` and never changed: File Exchange and the Add-On Explorer offer
  updates by it.
- Windows: the product has no Windows library; the toolbox declares Linux and macOS (Apple silicon) only.

## The release steps, in order

1. The candidate prerelease `release-candidate-<v>-<commit12>` exists (`tools/release_capi.py` candidate: it holds
   the native archives and `NATIVE-SHA256SUMS`).
2. Orchestrator: run the workflow on that tag (the macOS archive's floor must not be above the runner's macOS):
   `gh workflow run matlab-toolbox.yml --repo mojolearn/mojolearn --ref <tag> -f tag=<tag>`
   (optional: `-f matlab_release=R2024a`, `-f macos_runner=macos-14`).
3. When it is green: `gh run download <run id> --repo mojolearn/mojolearn -n mltbx-result -D <dir>` and, on the frozen
   checkout, `python3 tools/ops/verdict_table.py install --unit mltbx --run <dir> --job gh-<run id>`. The publish gate
   (`tools/release_capi.py --publish`) refuses until this row is passed, of that commit and of these native archives.
4. Download the toolbox: `gh run download <run id> --repo mojolearn/mojolearn -n mltbx -D <dir>`, and attach
   `mojolearn-<v>.mltbx` to the GitHub release of the version File Exchange follows:
   `gh release upload <release tag> <dir>/mojolearn-<v>.mltbx --repo mojolearn/mojolearn`.
5. Andrew, once: on File Exchange, Publish, Connect to GitHub, choose `mojolearn/mojolearn` and GitHub Releases. Each
   later release with a `.mltbx` attached becomes a new File Exchange version.

## The licence

The repository's licence is Apache-2.0, and a GitHub-linked File Exchange entry keeps it. A file uploaded to File
Exchange directly must be BSD-licensed, so Mojolearn is never uploaded directly: only through the GitHub connection.
