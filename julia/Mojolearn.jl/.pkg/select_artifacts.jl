# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# WHICH OF THE PACKAGE'S ARTIFACTS PKG INSTALLS. THE CONTRACT (Pkg.Operations `collect_artifacts`, Julia 1.7 and later,
# the same file BinaryBuilder writes into every JLL package): when a package directory holds both Artifacts.toml and
# .pkg/select_artifacts.jl, Pkg does not choose the artifacts itself; at `Pkg.add` / `Pkg.instantiate` it runs this file
# in a new `julia --startup-file=no` process, with the triplet of the platform it installs for as ARGS[1], and installs
# exactly the artifacts of the TOML this file prints on stdout (the dictionary
# `Artifacts.select_downloadable_artifacts` returns). A process that fails or prints no TOML stops the install, so this
# file never throws: every probe below answers "no" on any error, and it loads nothing but the standard libraries
# TOML, Artifacts, Libdl and Base.BinaryPlatforms (the package's environment is not resolved yet when Pkg runs it).
#
# Artifacts.toml gives the core archive (`mojolearn`) per platform and, on Linux x86-64, the NVIDIA and AMD archives
# (`mojolearn_nvidia`, `mojolearn_amd`), each with one more platform word: `mojolearn_cuda = "yes"` /
# `mojolearn_hip = "yes"`. A platform triplet cannot say whether a GPU driver is present, so this file adds both words to
# the platform from what the machine has, and Pkg's own matching then takes a GPU archive only where its driver is: the
# NVIDIA driver's library (libcuda.so.1) opens, or the AMD kernel driver's topology (/sys/class/kfd/kfd/topology/nodes)
# is there. A machine without a GPU gets "no" for both and installs the core archive alone. These probes decide only
# what is DOWNLOADED; which library the package then loads is the selector's (adapters/select/mojolearn_select.c, run
# when the package loads), which probes the devices themselves.
using TOML, Artifacts, Libdl, Base.BinaryPlatforms

function _probe(f)
    try
        return f() ? "yes" : "no"
    catch
        return "no"
    end
end

function augment_platform!(platform::Platform)
    linux = os(platform) == "linux"
    if !haskey(platform, "mojolearn_cuda")
        platform["mojolearn_cuda"] = linux ? _probe(() -> Libdl.dlopen("libcuda.so.1"; throw_error = false) !== nothing) : "no"
    end
    if !haskey(platform, "mojolearn_hip")
        platform["mojolearn_hip"] = linux ? _probe(() -> isdir("/sys/class/kfd/kfd/topology/nodes")) : "no"
    end
    return platform
end

artifacts_toml = joinpath(dirname(@__DIR__), "Artifacts.toml")
target_triplet = get(ARGS, 1, Base.BinaryPlatforms.host_triplet())
platform = augment_platform!(HostPlatform(parse(Platform, target_triplet)))
TOML.print(stdout, Artifacts.select_downloadable_artifacts(artifacts_toml; platform, include_lazy = true))
