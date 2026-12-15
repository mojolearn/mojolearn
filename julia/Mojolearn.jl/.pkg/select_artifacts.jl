# SPDX-License-Identifier: Apache-2.0
#
# WHICH OF THE PACKAGE'S ARTIFACTS PKG INSTALLS (Pkg runs this file, when present, in place of its own artifact choice,
# at `Pkg.add` / `Pkg.instantiate`, with the platform it installs for as ARGS[1], and installs the artifacts it prints
# as TOML; JLL packages ship the same file). Artifacts.toml gives the core archive (`mojolearn`) per platform and, on
# Linux x86-64, the NVIDIA and AMD archives (`mojolearn_nvidia`, `mojolearn_amd`) with one more platform word each:
# `mojolearn_cuda = "yes"` / `mojolearn_hip = "yes"`. A platform triplet cannot say whether a GPU driver is present, so
# this file adds the two words to the platform from what the machine has, and Pkg's own matching then takes a GPU
# archive only where its driver is: the NVIDIA driver's library (libcuda.so.1) loads, or the AMD kernel driver's
# topology (/sys/class/kfd/kfd/topology/nodes) is there. These two probes decide only what is DOWNLOADED; which library
# the package then loads is the selector's (adapters/select/mojolearn_select.c, run when the package loads), which
# probes the devices themselves. Standard libraries only (Pkg runs this before the package's environment exists).
using TOML, Artifacts, Libdl, Base.BinaryPlatforms

function augment_platform!(platform::Platform)
    linux = os(platform) == "linux"
    if !haskey(platform, "mojolearn_cuda")
        platform["mojolearn_cuda"] = linux && Libdl.dlopen("libcuda.so.1"; throw_error = false) !== nothing ? "yes" : "no"
    end
    if !haskey(platform, "mojolearn_hip")
        platform["mojolearn_hip"] = linux && isdir("/sys/class/kfd/kfd/topology/nodes") ? "yes" : "no"
    end
    return platform
end

artifacts_toml = joinpath(dirname(@__DIR__), "Artifacts.toml")
target_triplet = get(ARGS, 1, Base.BinaryPlatforms.host_triplet())
platform = augment_platform!(HostPlatform(parse(Platform, target_triplet)))
TOML.print(stdout, Artifacts.select_downloadable_artifacts(artifacts_toml; platform))
