# Modular component reviews

Use the [licensing rule](../AGENTS.md#modular-max-licensing) before selecting inputs. Work confined
to independently authored project material needs no package lookup. For a matching entry, reuse the
review across sessions and worktrees. Only investigate differences relevant to the task.

## Mojolearn development environment reviewed 2026-12-26

**Scope.** Local development and ordinary AI-assisted integration with the listed Pixi packages.
The five archives from `https://conda.modular.com/max/` have the same `info/licenses/LICENSE`,
the [August 18, 2026 Modular MAX Community License](https://www.modular.com/legal/max-license-august-2026)
§§1.3(d) and 1.4. Its SHA-256 is
`f35ac2dfeb4a3e9482468874a50ce4dfb16fc11c3aefd2a1b4d51c44515ed02d`.

| Material | Review result |
|---|---|
| MAX 26.7.0 and max-core 26.7.0, MAX-licensed portions | AI assistance may explain MAX or build software that runs on or interoperates with it. Never use these portions as AI inputs to reimplement or substitute for MAX, even indirectly. |
| Mojo 1.2.0 compiler, tooling and standard library source marked Apache-2.0 WITH LLVM-exception | Use under the marked terms, including for independent development. See the [Mojo announcement](https://www.modular.com/blog/mojo-open-source) and [component map](https://github.com/modular/modular/blob/main/LICENSE). |
| Installed Mojo packages and bundled components | The package metadata for all five archives says `LicenseRef-Modular-Proprietary`. Use the toolchain for local builds. Check a component's own header or license before relying on separate terms. The source license alone does not establish redistribution rights for binaries. |

**Matching a build.** The rows give package, platform, version, build and archive SHA-256. When the
environment is unknown, compare its installed records from the project root with this block using
the Bash command below. An unchanged environment needs no repeat command.

```text
max osx-arm64 26.7.0 3.14release cc8bfcb9fe98930c9f87c69b81bce8743650e10de16988ddf9b251948ce28655
max-core osx-arm64 26.7.0 release ca2d44800f0bac0a55233b98e99d1b3eb87c48794b13b52076f0d90dea24862a
mojo osx-arm64 1.2.0 release 15a11e832acae6cb52b32541d35d4feab608f265c6f8fb4b2d3569d7eeebd55c
mojo-compiler osx-arm64 1.2.0 release 1f5811bc7ff86dc8a684ddab6d9612a966529935fa184e204990323e573228de
mojo-python noarch 1.2.0 release 52905cdbe15595db926615438dd3bc8a74a5277e55c4e0821ccf45ee3719cdb7
```

```bash
diff -u <(sed -n '/^max osx-arm64 26[.]7[.]0 /,/^mojo-python noarch 1[.]2[.]0 /p' docs/MODULAR_LICENSE_REVIEW.md) \
  <(jq -r '[.name,.subdir,.version,.build,.sha256]|join(" ")' .pixi/envs/default/conda-meta/{max-,mojo-}*.json | LC_ALL=C sort)
```

For a changed build, different installation terms, new material or new use, check the affected
part and record its identity, license evidence, permitted use and review date. Isolate uncertain inputs.
The [release checks](RELEASE_CHECKLIST.md#modular-release-checks) still apply to dependency updates,
distribution and hosted services. This record grants no shipping approval.

## Runtime attribution reviewed 2026-12-30

**Scope.** Documentation of the runtime libraries that Mojolearn calls and
redistributes. The installed macOS builds match the hashes above.
`max-core` 26.7.0 supplies `libAsyncRTMojoBindings`. `mojo-compiler` 1.2.0
supplies `libAsyncRTRuntimeGlobals` and `libKGENCompilerRTShared`. Both
archives carry the August 18 terms with the license digest above.

The [published Linux core wheel](https://pypi.org/project/mojolearn-core/0.9.1/#files)
lists all three shared libraries under `mojolearn/lib/`. In
`tools/ops/capi_wheel.py`, `runtime_files` stages copies for distribution.
The packaging steps can change symbols, search paths, math imports and
macOS signatures. The runtime notice applies to those packaged copies.

The August terms distinguish derivative works (§1.1), application distribution
(§1.2) and separately licensed components (§1.4). The notice retains the
§1.1.4 attribution for the packaged binaries. This review does not determine
whether the packaging changes constitute a derivative work or establish
permission to distribute them. Check the applicable terms, component notices
and required license copies in each final package under the
[release checklist](RELEASE_CHECKLIST.md#modular-release-checks).
