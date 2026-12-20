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
them against `NATIVE-SHA256SUMS` (no library is compiled), and on each platform: prints what the libraries need from
the system (Linux: the highest GLIBCXX the libraries ask for against the libstdc++ MATLAB bundles, since MATLAB's copy
is the one loaded, a need above it a warning and the loads below the judge; macOS: each CPU library's minimum macOS
against the runner's, a need above it an error; on both, an archive with no library, a library that cannot be read or
no `matlab` on the path fails the step in a sentence), runs the MATLAB adapter's forms test
on real MATLAB (`matlab/mojolearn/tests/run_stub_forms.m`, the test GNU Octave runs, over its stand-in library that
computes nothing), builds the MEX with MATLAB's `mex` against the archive's header (`build_mojolearn('-relocatable')`),
packages the toolbox, installs it into a clean MATLAB (`matlab.addons.toolbox.installToolbox`; no `MOJOLEARN_*`
variable, nothing of the checkout on the path) and runs the install check every language runs, one fit and one predict
over the toolbox's own library (`matlab/install_check/toolbox_check.m`, then `install_check.m`). The Octave install
check of `tools/ops/install_checks.sh` is unchanged and stays its own `install matlab` row.

- Linux decides the row; macOS never blocks it. When MATLAB, its `mex` or the library cannot run on the free macOS
  runner, the row's detail says `maca64 NOT QUALIFIED (...)`, and when the macOS MEX was not built the toolbox carries
  Linux only (the detail says `glnxa64 only`). Whether such a toolbox is attached is Andrew's call: the release's
  toolbox step reruns a macOS job no hosted runner took, fails on any other macOS failure, and takes a Linux-only
  toolbox only with `pixi run release <version> --toolbox-linux-only`.
- What the row records: `logs/install/mltbx.log` opens with one `SUMMARY` line per platform (the runner's OS and image,
  `matlabRelease` with its update, `version`, `computer('arch')`, each job's outcome), then every job's log.
- What the toolbox holds: `+mojolearn/` with the MEX of each platform carried, `lib/glnxa64/` and `lib/maca64/` (each
  the core archive's `lib/` byte for byte, less the GPU libraries: the Metal ones on macOS), `LICENSE`, `NOTICE` and
  `mojolearn_getting_started.m`. No test, build script, C source or other language.
- macOS: its CPU libraries are linked for macOS 11.0 and the Mojo runtime supports macOS 15 and later; the toolbox's
  description says macOS 15. The macOS archive's name carries the whole wheel's floor, its Metal libraries included
  (compiled on a macOS 26 machine they say 26), which the toolbox leaves out.
- Size: estimated 80 to 100 MB (the CPU sets, compressed); the workflow prints the real size. File Exchange's limit for
  a GitHub-linked toolbox is not known to us (unverified); a GitHub release asset may be up to 2 GiB. If it must
  shrink, the platform libraries leave first: the toolbox would carry the package and the MEX files only and fetch
  the release's native archive into `prefdir` at first use, checked against its sha256 (option (b) of the brief that
  made the toolbox).
- Licensing: MathWorks' setup-matlab README says "Public project and MATLAB batch licensing do not support external
  language interfaces". As far as known (not checked against MathWorks' text) that means calling Python, Java, .NET,
  COM or C++ libraries from MATLAB and the MATLAB Engine APIs; building and calling a C MEX file is ordinary MATLAB.
  MathWorks' documentation lists MEX among its external-language pages too, so this is unverified until the first
  run: a licence refusal in the mex or install step is that limit.
- How it finds its library: when `MOJOLEARN_LIB_DIR` is not set, the package sets it to the toolbox's
  `lib/<computer('arch')>/` once per session (`+mojolearn/Model.m` `toolbox_library`). A GPU user unpacks the release's
  native archives (the core archive, and on Linux the NVIDIA or AMD archive over it) and sets `MOJOLEARN_LIB_DIR` to
  their `lib/`; the variables keep winning, as in a checkout.
- Its minimum MATLAB release is the release that built the MEX files (input `matlab_release`, R2024b by default: the
  first MATLAB whose bundled libstdc++ on Linux has the GLIBCXX_3.4.30 the core library needs; R2023b and R2024a
  bundle GLIBCXX_3.4.28 and cannot load it, measured on GitHub's runners on 2026-12-18). The package's own code needs R2018b (`matlab/package_toolbox.m` says why).
- Its identifier is fixed in `matlab/package_toolbox.m` and never changed: File Exchange and the Add-On Explorer offer
  updates by it.
- Windows: the product has no Windows library; the toolbox declares Linux and macOS (Apple silicon) only. The flags
  are MathWorks' `ToolboxOptions.SupportedPlatforms` fields: `Glnxa64`, and for macOS `Maci64` (R2023a to R2025b) or
  `Mac` (R2026a on); no release has a `Maca64` field. `matlab/package_toolbox.m` sets a flag only where the release has
  it; a carried platform with no flag prints `TOOLBOX_UNDECLARED` and the packaging goes on.

## The release steps, in order

1. The candidate prerelease `gate-inputs-<v>-<commit12>` exists (`tools/release_capi.py` candidate: it holds
   the native archives and `NATIVE-SHA256SUMS`).
2. `tools/release_capi.py` step `toolbox` does steps 2 and 3 (lane w505, the next release on): it dispatches the
   workflow on that tag with `-f token=<word>` (the token ends the run-name, so it finds its own run), reads it on a
   rerun and, green, writes the row. By hand, only when the step cannot: run the workflow on that tag:
   `gh workflow run matlab-toolbox.yml --repo mojolearn/mojolearn --ref <tag> -f tag=<tag>`
   (optional: `-f matlab_release=R2024a`; the macOS runner is `macos-15`, the Mojo runtime's floor).
   A trial from a branch, over an existing candidate's native archives:
   `gh workflow run matlab-toolbox.yml --repo mojolearn/mojolearn --ref <branch> -f tag=<candidate tag> -f trial=true`.
   It skips only the check that the ref is the tag, and is refused on a tag ref (a trial runs from a branch); its
   result is the artifact `mltbx-trial-result`, marked `trial`, which `verdict_table.py` refuses, and the publish step
   takes the toolbox only from the run the passed row names, on the gate tag, so a trial never makes or feeds the
   publish gate's row. Branch off the candidate's commit.
3. When it is green: `gh run download <run id> --repo mojolearn/mojolearn -n mltbx-result -D <dir>` and, on the frozen
   checkout, `python3 tools/ops/verdict_table.py install --unit mltbx --run <dir> --job gh-<run id>`. The publish gate
   (`tools/release_capi.py --publish`) refuses until this row is passed, of that commit and of these native archives.
4. The publish step downloads the toolbox from the successful workflow run recorded in that row.
   It checks the tag, commit and checksum, then attaches the toolbox and its checksum file to the draft
   before publishing the immutable prerelease.
5. Andrew, once: on File Exchange, Publish, Connect to GitHub, choose `mojolearn/mojolearn` and GitHub Releases. Each
   later release with a `.mltbx` attached becomes a new File Exchange version. File Exchange reads only GitHub
   releases whose tag is a version, so the record step makes the release `v<version>` with the toolbox attached.

## The description on File Exchange

A File Exchange entry connected to GitHub offers two descriptions. "GitHub README" shows the repository's README,
which opens with `pip install` and a Python quick start: wrong for a MATLAB user. Use "Custom". The record step
writes its text for each release, `FILE-EXCHANGE-DESCRIPTION.txt`, and attaches it to the GitHub release
`v<version>` beside the toolbox (`tools/ops/file_exchange.py`): the introduction of `matlab/README.md` as it
stands, the install line of this version's toolbox file, and the README's own MATLAB example, as plain text. Andrew
copies it into the Custom field when the wording changed.

## The licence

The repository's licence is Apache-2.0, and a GitHub-linked File Exchange entry keeps it. A file uploaded to File
Exchange directly must be BSD-licensed, so Mojolearn is never uploaded directly: only through the GitHub connection.
