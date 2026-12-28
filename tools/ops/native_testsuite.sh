#!/bin/bash
# tools/ops/native_testsuite.sh build|run -- THE TESTSUITE CHECK FILES of checks/native_tests/ (lane ts-pilot,
# 2026-11-22; docs/plans/TESTSUITE_CONVERSION.md). A file whose second line is `# native-check: <columns>` is one check:
# its `test_*` functions run by the standard library's TestSuite from its own main(). No wrapper and no registry.
# Run with the checkout under test as the working directory (as tools/ops/native_checks_steps.sh is).
#
#   build <column> <bindir> <outdir>   compile every TestSuite file of the column, GROUPED (lane ts-build, 2026-11-22;
#                                      tools/ops/native_testsuite_groups.py): the checks of each LIBRARY UNIT of
#                                      tools/ops/capi_units.json (`shared` for checks of no unit) split into programs
#                                      of at most TARGET_SECONDS estimated compile each, never fewer programs than the
#                                      cores while there are that many checks (PROGRAMS SIZED FOR WALL TIME there),
#                                      planned over the SELECTED checks only (IN_FILTER / IN_FILTER_FILE: a program
#                                      never holds a check this run does not run), each one
#                                      `mojo build`, so the code its members share compiles once per group, not once
#                                      per file. <bindir>/ts/<name> is a short wrapper that runs its group's binary
#                                      (<bindir>/tsg/group_<k>) with MOJOLEARN_TS_FILE=<name>: same command line
#                                      (--only, --skip, --skip-all), same output, one process per file. A group that
#                                      fails to compile is rebuilt one file at a time, so a file that fails gets its
#                                      own result (<outdir>/results/<name>.txt, the compile's first errors) and no
#                                      binary, and its group's other files build on. The plan's singles (a file that
#                                      cannot share a program) compile alone, as before.
#                                      The compiles run side by side (native_testsuite_groups.py compile): up to the
#                                      allocation's cores (NC_TS_JOBS caps them), longest estimate first, each admitted
#                                      by its MEASURED peak (the box's record of compiles, NC_TS_COSTS, default
#                                      $NC_TS_CACHE/compile-costs.tsv; compile_unit appends every compile) through the
#                                      memory gate the split library uses (tools/ops/capi_split.py MemoryGate), within the
#                                      box ledger when the build is a box job's unit. The step prepares
#                                      what the files need itself: the generated sources (tools/generated_sources.py),
#                                      the fixture packs (tools/fixture_packs.py unpack), the column's defines
#                                      (NC_DEFINES) and target (NC_TARGET), default the column's C library's own
#                                      (tools/ops/capi_build.sh --print-flags of its target, identical: column_flags),
#                                      plus the device column's MOJOLEARN_RESIDENT_UPLOAD_COUNT=1.
#                                      Exit 0 even when a file failed (its own row is red); 2 on a setup failure.
#                                      NC_TS_CACHE=<dir> (the box jobs set it) reuses a group program or single
#                                      whose inputs did not change since an earlier build on the box, and
#                                      NC_TS_URLS (a map the Mac staged at submit) since a build on any box, through
#                                      R2 (tools/ops/native_testsuite_cache.py); unset, everything compiles.
#   one <column> [-D DEFINE ...] <name> ...
#                                      build each named file alone (the build step's defines and target, plus the given
#                                      defines) and run it, its output on stdout; exit 0 when every one passed (the
#                                      pixi tasks check-native-cpu / check-native-gpu, the e1 scripts)
#   run <column> <bindir> <outdir> <name>
#                                      run one TestSuite check as one process (timeout IN_TIMEOUT, default 900 s) and
#                                      write <outdir>/results/<name>.txt from its Summary line. A CRASH (signal, no
#                                      summary: the binary's buffered output is lost, checked 2026-11-22) is localised:
#                                      the tests are listed with `--skip-all` and each runs alone with `--only <test>`;
#                                      a test that crashes alone is reported `CRASHED <test> rc=<rc>` (the result's first
#                                      error). When the file never compiled (its build result exists, no binary) the
#                                      build's result stands.
#   link <column> <bindir> <outdir>    build only the LINKED check files of the column (below), each its own program
#                                      <bindir>/ts/<name>; `build` runs the same step after its groups unless
#                                      NC_LINK_IN_BUILD=0 (the CPU box runs it as its own unit, outside the build lock)
#   is <name>                          exit 0 when <name> is a TestSuite check file
#   program <column> <src> <out>       one linked program that is no check (the one-time cross-vendor test's,
#                                      tests/native/cross_vendor_once.mojo), built as a linked check is
#   flags <column> / lib <column>      the column's check compile flags; its C library's target, directory and front
#                                      file name (one line each: the one definition the other tools read)
#
# THE LINKED CHECKS (lane parity-link, 2026-12-11). A check file that imports mojo_api (the Mojo adapter) reaches the
# product through the BUILT C library, as every language does (src/mojo_api/LINKING.md): it is compiled WITHOUT the
# core (no column or mode define, an include root holding only checks/, mojo_api/ and tests/native/ as the package
# `native`, so a core import fails the build instead of compiling a second core into the program: two copies of the
# core's process state in one process). They live in tests/native/ (tests of the adapter over the library, not core
# checks: lane cxa-parity, 2026-12-12), which the adapter fence (tools/ops/check_python_only_in_adapter.py) exempts.
# and linked against the job's library: MOJOLEARN_LIB_DIR (default ./build/capi), MOJOLEARN_LIB_NAME (default
# mojolearn_core on the cpu column, mojolearn_core_<NC_LIB_TARGET, default sm_89>_identical on the gpu column: the
# GPU column's library) and MOJOLEARN_RUNTIME_LIB_DIR (default ./.pixi/envs/default/lib), the variables
# of src/mojo_api/LINKING.md's build, with -rpath to both directories (--disable-new-dtags on
# Linux, so the loader applies them to the library's own Mojo runtime dependencies too) and LD_LIBRARY_PATH naming
# both at run time. Such a file is never put in a group program (a group holds core-compiled checks). When the library
# is missing, NC_LINK_BUILD_LIB=1 builds it first (and, on a device column, the CPU column's library beside it, which a
# device library opens for device='cpu': link_prepare) (tools/ops/capi_build.sh --split, the column's target: its units side
# by side across the allocation's cores, each `-j 1`, admitted by memory, tools/ops/capi_split.py build; built after the
# check programs' compiles, so the two never share the memory; on the box under the build lock its job's scheduler
# holds); otherwise every linked check gets a red
# result naming the missing library, so a planned check that was not built still reads red. (NC_LINK_NO_LIBRARY=not-run,
# a NOT RUN row for a runner that builds no library, existed only for .github/workflows/native-checks.yml; both were
# deleted 2026-12-12, lane w13-ci: every runner of these checks is a box job that has or builds the library.)
#
# THE FAST MODE (2026-12-16; tools/ops/check_tiers.py THE FAST CHECKS says which checks): NC_MODE=fast builds and runs
# the DEVICE column's checks as a `fast` library is built: the flags are capi_build.sh --mode fast of the column's target
# (no numeric define), the library beside them libmojolearn_core_<target>_fast, its units keyed for that mode. Nothing
# else differs. The CPU column has no fast form (capi_build.sh refuses --target host --mode fast), so it is refused here.
#   NC_TS_PREPARED=1        the caller wrote the generated sources and unpacked the fixtures in this tree already (two
#                           builds side by side in one tree must not write them at once)
#   NC_TS_LIB_COMMIT=<sha>  the library in MOJOLEARN_LIB_DIR is the release candidate's of that commit, each file checked
#                           against the release's SHA256SUMS by the caller (tools/ops/capi_gpu_gate_job.sh): it is this
#                           checkout's when the tree is that commit, unchanged, and its keys record is not compared (the
#                           record holds the build machine's C compiler, which a GPU box does not have)
#   place <column> <bindir>  programs built on ANOTHER machine (a <bindir> holding its ts/ and tsg/ only) made runnable on
#                           this one: each program that opens the built units gets its run directory here, its links
#                           into this machine's library (MOJOLEARN_LIB_DIR). A program needs nothing else of the machine
#                           that runs it: it was linked against the toolchain's own runtime, which `run` names first from
#                           this checkout's environment, and it finds the units in its run directory
#
# Parallel plan (AGENTS.md hard rules): the programs are sized so there are at least as many as cores (while there are
# that many checks) and none is estimated over TARGET_SECONDS, then compiled side by side up to the allocation's cores,
# each admitted by its measured peak; the runner prints busy cores of total every minute (testsuite compile: BUSY).
# Each program is a one-thread `mojo build` (`-j 1`, Andrew 2026-12-06); the linked checks are one-thread compiles of
# the adapter and one file each (about a minute, no core), all at once up to min(cores, memory x 0.8 /
# NC_TS_LINK_PEAK_MB, default 3000: an ESTIMATE until a job records the first measured peak in the unit lines). The
# runs are one process per file, dealt across the cores by the caller (cpu_box_checks_job.sh slices,
# native_checks_gpu_job.sh xargs). Inside a file TestSuite runs its tests in order (the library's loop); a case table
# inside one test runs across the cores (checks/native_tests/testsuite_cases.mojo check_cases).
set -u
cmd=${1:-}
PY=python3
python3 -c 'import sys' 2> /dev/null || PY="pixi run python3"
TS_MODE=${NC_MODE:-identical}
case "$TS_MODE" in identical|fast) ;; *) echo "testsuite: NC_MODE is identical or fast, not $TS_MODE" >&2; exit 2 ;; esac

# What every TestSuite file needs before it compiles: the gitignored generated modules (the archive Unicode table, the
# tokenizer table) and the fixture directories tracked as packs. Logs to <dir>.
prepare() {
    [ "${NC_TS_PREPARED:-0}" != 1 ] || return 0
    $PY tools/generated_sources.py prepare --repo "$PWD" < /dev/null > "$1/generated-sources.log" 2>&1 \
        || { echo "testsuite: generated sources failed ($1/generated-sources.log)"; return 1; }
    # the AnnData / MuData tables the planner embeds (gitignored; lane extras-into-core, audit 2026-12-09)
    $PY tools/ops/embed_framework_tables.py < /dev/null >> "$1/generated-sources.log" 2>&1 \
        || { echo "testsuite: tools/ops/embed_framework_tables.py failed ($1/generated-sources.log)"; return 1; }
    if [ -f tools/fixture_packs.py ]; then
        $PY tools/fixture_packs.py unpack > "$1/fixture-unpack.log" 2>&1 \
            || { echo "testsuite: fixture unpack failed ($1/fixture-unpack.log)"; return 1; }
    fi
}

# lib_target <column>: the C library target of the column (tools/ops/capi_build.sh --target): host on the CPU column;
# on the device column NC_LIB_TARGET, default sm_89 (the L40S) on Linux and metal on macOS. One definition for the
# check programs' flags (column_flags), the library they link or open (link_env) and the fault runner.
lib_target() {
    if [ "$1" = cpu ]; then echo host
    elif [ "$(uname -s)" = Darwin ]; then echo "${NC_LIB_TARGET:-metal}"
    else echo "${NC_LIB_TARGET:-sm_89}"; fi
}

# The column's defines and the target: the caller's NC_DEFINES / NC_TARGET, else the ones the column is checked with.
# THE C LIBRARY'S OWN FLAGS (audit w46-build, 2026-12-13): a unit-front check program compiles a copy of the front's
# code and opens the BUILT units (THE UNIT FRONT FOR CHECKS below), so its struct layouts, slot words, device, vendor
# and mode words must be the library's: the flags are capi_build.sh --print-flags of the column's library target and
# the identical mode (the one source of a column's flags; it honours MOJOLEARN_LINUX_CPU / _FEATURES and
# MOJOLEARN_APPLE_ACCELERATOR as the library build does), split into the -D words (TS_DEFINES) and the rest
# (TS_TARGET). Before, the defines and the x86-64-v3 / apple-m1 pin were copied here, and the device column named no
# --target-accelerator (the compiler's default device, not the library's NC_LIB_TARGET). The device column adds the
# checks' own instrumentation define MOJOLEARN_RESIDENT_UPLOAD_COUNT=1 (core/resident_upload_count.mojo: no struct
# layout or slot word changes with it; its readers stay whole-core, native_testsuite_groups.py whole_core_reason; the
# device hand-off's counts are kept in every build, units included, so their reader w25_pipeline runs in the front).
column_flags() {
    local f w prev="" d="" t=""
    f=$(bash tools/ops/capi_build.sh --target "$(lib_target "$1")" --mode "${TS_MODE:-identical}" --print-flags) \
        || { echo "testsuite: no flags for the $1 column (tools/ops/capi_build.sh --target $(lib_target "$1") --mode ${TS_MODE:-identical} --print-flags)" >&2; return 2; }
    for w in $f; do
        if [ "$prev" = -D ]; then d="$d -D $w"; prev=""
        elif [ "$w" = -D ]; then prev=-D
        else t="${t:+$t }$w"; fi
    done
    d=${d# }
    [ "$1" = cpu ] || d="$d -D MOJOLEARN_RESIDENT_UPLOAD_COUNT=1"
    TS_DEFINES=${NC_DEFINES-$d}; TS_TARGET=${NC_TARGET-$t}
}

# opened_libraries <trace prefix> <program file name> [<own suffix>]: the built C libraries the traced processes opened
# (`run` WHICH BUILT LIBRARIES THE CHECK OPENS: files <prefix>.<digits>, glibc's or dyld's), a comma list: `front` and
# the units' names for the column's own library, whose files end in <own suffix> (none on the CPU column,
# `_sm_89_identical`); on a device column `cpu:` before those of the CPU column's library beside it, and on a fast column
# `identical:` before those of the target's identical one (tools/ops/verdict_table.py device_libraries: the same words).
# `none` for none; "" when no trace shows the program itself starting (then nothing is known). A file of any other name
# gives a name no key has, and the row is decided by its key
opened_libraries() {
    local own=${3:-} ident="" f base where got=""
    cat "$1".[0-9]* 2> /dev/null | grep -E 'transferring control: |<[0-9A-Fa-f-]{36}> /' | grep -F "/$2" > /dev/null || return 0
    case "$own" in *_fast) ident=${own%_fast}_identical ;; esac
    for f in $(cat "$1".[0-9]* | grep -oE 'libmojolearn_(core|unit)[A-Za-z0-9_]*\.(so|dylib)' | sort -u); do
        base=${f%.*}; base=${base#libmojolearn_}; where=""
        if [ -n "$own" ]; then
            if [ "${base%"$own"}" != "$base" ]; then base=${base%"$own"}
            elif [ -n "$ident" ] && [ "${base%"$ident"}" != "$base" ]; then base=${base%"$ident"}; where=identical:
            else where=cpu:; fi
        fi
        if [ "$base" = core ]; then base=front; else base=${base#unit_}; fi
        got="$got $where$base"
    done
    [ -n "$got" ] || { echo none; return 0; }
    printf '%s\n' $got | sort -u | tr '\n' ',' | sed 's/,$//'
}

# dyld_names_opens <out dir>: whether this Mac's dyld, asked for DYLD_PRINT_LIBRARIES into a file, names what a program
# opens WHILE IT RUNS (dlopen), and a child process adds its lines to the same file and takes none away: the toolchain's
# python imports one extension module and starts itself again to import another; both must be named there. Asked once per
# out dir (its answer in logs/.dyld-names-opens). Without it a trace that lost a library would read as one that opened none
dyld_names_opens() {
    local kept="$1/logs/.dyld-names-opens" f="$1/logs/.dyld-probe.$$"
    case "$f" in /*) ;; *) f="$PWD/$f" ;; esac
    if [ ! -f "$kept" ]; then
        rm -f "$f"
        pixi run env DYLD_PRINT_LIBRARIES=1 "DYLD_PRINT_TO_FILE=$f" python3 -c \
            'import _ctypes, subprocess, sys; subprocess.run([sys.executable, "-c", "import _json"])' > /dev/null 2>&1
        if grep -q '/_ctypes\.' "$f" 2> /dev/null && grep -q '/_json\.' "$f"; then echo yes; else echo no; fi > "$f.word"
        mv "$f.word" "$kept"; rm -f "$f"
    fi
    grep -qx yes "$kept"
}

# ---- the linked checks (header: THE LINKED CHECKS)

# A check file that imports the Mojo adapter.
# Or that imports the linked checks' own package `native` (tests/native, which exists only in the link include root,
# link_prepare): cpc1-0098, 14 suites (parity_b_misc, models, names, ...) import mojo_api only through
# native.parity_b_common, were read as core-compiled, grouped, and failed at link with "undefined reference to
# `mojolearn_estimator_class'" (a core-compiled program links no library). Same pattern: native_testsuite_cache._LINKED.
is_linked() { grep -qE '^[[:space:]]*(from|import)[[:space:]]+(mojo_api|native)([.[:space:]]|$)' "$1"; }

# link_env <column>: LNK_DIR, LNK_NAME, LNK_RT (the library a linked check links and the Mojo runtime beside it) and
# LNK_LIB (the library file, empty when absent).
link_env() {
    local def=mojolearn_core
    [ "$1" = cpu ] || def="mojolearn_core_$(lib_target "$1")_${TS_MODE:-identical}"
    LNK_DIR=${MOJOLEARN_LIB_DIR:-$PWD/build/capi}
    LNK_NAME=${MOJOLEARN_LIB_NAME:-$def}
    LNK_RT=${MOJOLEARN_RUNTIME_LIB_DIR:-$PWD/.pixi/envs/default/lib}
    LNK_LIB=""
    for f in "$LNK_DIR/lib$LNK_NAME.so" "$LNK_DIR/lib$LNK_NAME.dylib"; do [ -f "$f" ] && LNK_LIB=$f && break; done
}

# host_lib_file <dir>: the CPU column's front library in <dir> (libmojolearn_core.so / .dylib), empty when absent.
host_lib_file() {
    local f
    for f in "$1/libmojolearn_core.so" "$1/libmojolearn_core.dylib"; do [ -f "$f" ] && echo "$f" && return 0; done
    return 0
}

# link_build <column> <target> <lib name>: one split library of <target> into LNK_DIR (tools/ops/capi_build.sh --split),
# log logs/link-library-<column>-<target>.log; tried ONCE per process and directory (link_prepare is called by the
# build, do_link and `one`: a failed build is said once, never compiled again within the same run).
link_build() {
    local column=$1 target=$2 name=$3 log rc=0 mode=identical
    case " ${LNK_TRIED:-} " in *" $LNK_DIR:$target "*) return 0 ;; esac
    LNK_TRIED="${LNK_TRIED:-} $LNK_DIR:$target"
    log="$TS_OUT/logs/link-library-$column-$target.log"
    echo "testsuite link: no lib$name in $LNK_DIR: building it (tools/ops/capi_build.sh --target $target --split)"
    # (no lock here: on the box the caller's scheduler holds the build lock for this unit, tools/ops/box_mem_sched.sh;
    # NC_LINK_LOCK, a flock taken here while the unit held its ledger entry, deadlocked cpc1, lane w8-boxlock)
    # NO `env MOJOLEARN_COMPILE_JOBS=1` HERE (GPU job nvc1-0002, 2026-12-14): the variable is part of every unit key
    # (tools/ops/capi_split.py KEY_ENV; unset and "1" hash differently although the build's default IS 1), the
    # build recorded its keys with it set and the run step's key guard (check_overlay.py libkeys) computed this
    # checkout's keys with it unset: all 25 unit keys read as another build's and 551 checks were NOT RUN beside
    # units this very job had built. The build and the guard now see the same environment, whatever it is
    # THE UNIT STORE (tools/ops/unit_store.py build, lane w101-unit-store): the units a store holds by key are fetched,
    # only the misses are built (capi_build.sh --split, chosen units), what was built is put; with no store configured
    # (MOJOLEARN_UNIT_STORE_URLS, MOJOLEARN_UNIT_STORE) it runs exactly `capi_build.sh --target T --mode identical
    # --split --out-dir LNK_DIR`, the line it replaced. Its summary line is said here
    # (the CPU column's library is identical in every mode: there is no fast host library)
    [ "$target" = host ] || mode=${TS_MODE:-identical}
    python3 tools/ops/unit_store.py build --target "$target" --mode "$mode" --out-dir "$LNK_DIR" > "$log" 2>&1 || rc=$?
    grep -m 1 "^unit_store: $target $mode: libraries" "$log" || true
    [ "$rc" = 0 ] && return 0
    echo "testsuite link: the lib$name build failed (rc $rc, logs/${log##*/})"
    if [ "$target" = host ]; then
        # a CPU column's front left by its own failed build is no library: removed, so a device='cpu' call fails with
        # the product's own words (the file is missing) and the run's key guard (host_beside_why) never meets a front
        # that no record describes
        rm -f "$LNK_DIR/libmojolearn_core.so" "$LNK_DIR/libmojolearn_core.dylib"
        echo "testsuite link: the checks that ask for device='cpu' on the $column column fail with the library's own words (no libmojolearn_core in $LNK_DIR)"
    fi
}

# candidate_lib: the library in LNK_DIR is the release candidate's of this very commit (NC_TS_LIB_COMMIT, header): the
# tree holds that commit and nothing changed over it
candidate_lib() {
    [ -n "${NC_TS_LIB_COMMIT:-}" ] || return 1
    . tools/ops/tree_commit.sh
    [ "$(tree_commit .)" = "$NC_TS_LIB_COMMIT" ] && BOX_EXPECT_DIRTY_SYNC=0 sync_state_ok . > /dev/null
}

# host_beside_why <column> <cache>: '' (rc 0) when the CPU column's library beside a device column's library in LNK_DIR
# is this checkout's or absent (a device='cpu' call then fails with the library's own words); else prints why not
# (rc 1). The same guard as the column's own library (check_overlay.py libkeys: its <front>.unit-keys.json against this
# checkout's unit keys, target host), with its own answer file <cache> (one answer per file: sharing the column's
# would recompute both on every check). On the CPU column, or a job that links libmojolearn_core itself, nothing.
host_beside_why() {
    local host why
    [ "$1" != cpu ] && [ "$LNK_NAME" != mojolearn_core ] || return 0
    [ -z "${NC_TS_LIB_COMMIT:-}" ] || ! candidate_lib || return 0
    host=$(host_lib_file "$LNK_DIR")
    [ -n "$host" ] || return 0
    why=$($PY tools/ops/check_overlay.py libkeys --lib-dir "$LNK_DIR" --front "${host##*/}" --target host \
          --mode identical --cache "$2" 2>&1) && return 0
    echo "${why:-the key check failed}"
    return 1
}

# link_prepare <column> <bindir>: the include root (only checks/, mojo_api/ and tests/native/ as `native`, symlinked)
# and TS_LINK_FLAGS (the target, the LINKING.md linker words; link_compile names the one compiler thread on its
# line), exported for link_unit; builds the library first when
# NC_LINK_BUILD_LIB=1 and it is missing. Returns 1 when there is no library to link.
# THE CPU COLUMN'S LIBRARY BESIDE A DEVICE LIBRARY (lane w73-cpu-beside, GPU job nvc1-0003, 2026-12-14: 12 checks
# failed "device='cpu' runs in the CPU column's library libmojolearn_core.so, which this cuda identical library loads
# from its own directory ... could not be loaded"): a GPU library serves device='cpu' by opening libmojolearn_core
# from its own directory (src/core/column_forward.mojo `_open_library`), as the release wheel ships them, so on a
# device column NC_LINK_BUILD_LIB=1 also builds the CPU column's split library into LNK_DIR when it is absent. Both
# go into ONE directory the way the release does it (tools/ops/capi_release_build_job.sh: every split library into
# build/capi, one after another): units.json keeps every other front's rows and only replaces its own
# (tools/ops/capi_split.py judge_kept_rows), the unit files carry the front's suffix (libmojolearn_unit_<u>.so beside
# libmojolearn_unit_<u>_sm_89_identical.so), the keys file is per front (<front>.unit-keys.json), libMojolearnMath is
# target-independent and written by an atomic rename (host_math.build_helper), columns.json and the selector are
# rewritten over the whole directory. SEQUENCED, NOT SIDE BY SIDE: two capi_split.py builds into one directory would
# race on units.json (each reads it, then writes kept + built rows: the later writer drops the earlier's), on
# peaks.tsv and compile_history.tsv, and on the per-library logs (logs/front.log and logs/<unit>.log have the same
# names for every column), and each gates memory on its own (MemoryGate) beside the other's unseen compiles. The cost
# is each build's tail only: inside a build the units already run side by side on every allowed core as memory admits
# (longest first, compile_sched), so cores idle only while a build's last long units finish. ORDER: the column's own
# library first (every check of the column needs it; a CPU build that fails leaves it standing), then the CPU
# column's. The CPU build plans each unit's memory from the host target's own compile_history.tsv rows when the
# directory has them, else from the peaks.tsv the device build left there (capi_split.py build: an estimate of
# another target's compile of the same unit; the MemoryGate re-reads free memory at every admission either way).
# (audit w73a-cpu-beside: the device library's <front>.unit-keys.json names units.json by its sha256, which the CPU
# build then rewrites; the run's key guard compares unit keys only, so nothing here reads that digest. The release
# builds into one directory the same way. A unit-front program opens the CPU library from ITS run directory, which
# check_overlay.py run_dir links to the CPU front and its units in LNK_DIR on a device column.)
link_prepare() {
    link_env "$1"
    if [ "${NC_LINK_BUILD_LIB:-0}" = 1 ]; then
        [ -n "$LNK_LIB" ] || { link_build "$1" "$(lib_target "$1")" "$LNK_NAME"; link_env "$1"; }
        # (audit w73a-cpu-beside: only beside a device library that is there: without it no check of the column runs,
        # and the CPU build would only add its whole wall, about half an hour on a 14-core pod, to a job already red)
        if [ -n "$LNK_LIB" ] && [ "$LNK_NAME" != mojolearn_core ] && [ -z "$(host_lib_file "$LNK_DIR")" ]; then
            # the keys record of a CPU library that is not there describes nothing (and a failed build writes none)
            rm -f "$LNK_DIR/libmojolearn_core.unit-keys.json"
            link_build "$1" host mojolearn_core
        fi
        link_env "$1"
    fi
    [ -n "$LNK_LIB" ] || return 1
    TS_LINK_INC="$2/tslink-inc"
    mkdir -p "$TS_LINK_INC"
    ln -sfn "$PWD/src/checks" "$TS_LINK_INC/checks"
    ln -sfn "$PWD/src/mojo_api" "$TS_LINK_INC/mojo_api"
    ln -sfn "$PWD/tests/native" "$TS_LINK_INC/native"   # the linked checks' package (their helpers: native.parity_a_*)
    # THE CORE'S STATELESS LEAF MODULES A LINKED CHECK MAY IMPORT (job cpc1-0011: release_hf_tokenizers reads its
    # reference answers with the core's JSON reader and failed "unable to locate module 'core'"): a package `core` that
    # holds ONLY these files, so a linked check reads JSON with the one reader and never with a copy of it. Each holds no
    # process state (no module-level var, no global) and imports only another module of this list, so the program's own
    # compiled copy shares nothing with the library's. THE ONE LIST: link_compile admits exactly these and
    # tools/ops/check_imports_defined.py (merge check `imports`) reads this line and refuses any other core or capi
    # module in a linked check's import closure.
    TS_LINK_CORE="native_json_value text_utf8"
    mkdir -p "$TS_LINK_INC/core"
    ln -sfn "$PWD/src/core/__init__.mojo" "$TS_LINK_INC/core/__init__.mojo"
    local leaf
    for leaf in $TS_LINK_CORE; do ln -sfn "$PWD/src/core/$leaf.mojo" "$TS_LINK_INC/core/$leaf.mojo"; done
    local dtags=""
    [ "$(uname -s)" = Linux ] && dtags="-Xlinker --disable-new-dtags"
    TS_LINK_FLAGS="$TS_TARGET -Xlinker -L$LNK_DIR -Xlinker -l$LNK_NAME $dtags -Xlinker -rpath -Xlinker $LNK_DIR -Xlinker -rpath -Xlinker $LNK_RT"
    export TS_LINK_INC TS_LINK_FLAGS TS_LINK_CORE
}

# link_compile <src> <dst> <log>: one linked check program (the file through the include root, so its imports resolve
# to checks/, mojo_api/, native/ and the core leaves of TS_LINK_CORE only). A file that names any other core/ or capi/
# module is refused before the compile (the modules it imports: tools/ops/check_imports_defined.py, at the merge).
link_compile() {
    local src=$1 dst=$2 log=$3 staged
    local hits leaves
    leaves=$(echo "${TS_LINK_CORE:-}" | tr ' ' '|')
    hits=$(grep -nE '^[[:space:]]*(from|import)[[:space:]]+(core|capi)([.[:space:]]|$)' "$src" \
           | grep -vE "^[0-9]+:[[:space:]]*from[[:space:]]+core\.(${leaves:-^})[[:space:]]+import" | head -n 3)
    if [ -n "$hits" ]; then
        echo "error: refused: $src links the core library and imports the core (two copies of its process state): $hits" > "$log"
        return 2
    fi
    case "$src" in
        tests/native/*) staged="$TS_LINK_INC/native/${src#tests/native/}" ;;   # the package `native` (link_prepare)
        src/*) staged="$TS_LINK_INC/${src#src/}" ;;
        *) staged="$PWD/$src" ;;
    esac
    # one compiler thread, named on the line (AGENTS.md "Compiles"; tools/test_compile_jobs.py reads it here)
    pixi run mojo build -j "${MOJOLEARN_COMPILE_JOBS:-1}" $TS_LINK_FLAGS -I "$TS_LINK_INC" -o "$dst" "$staged" > "$log" 2>&1
}

# link_unit <name> <src>: compile one linked check into TS_BIN/ts/<name>; a failure writes its result row now. Run by
# xargs, so exported.
link_unit() {
    local name=$1 src=$2 log="$TS_OUT/logs/build-ts-$1.log" t0 rc
    t0=$(date +%s)
    # (GNU time only: macOS has a /usr/bin/time with no -v, and every check then ended in its usage line, 2026-12-19)
    if [ -x /usr/bin/time ] && /usr/bin/time -v true > /dev/null 2>&1; then
        /usr/bin/time -v -o "$log.time" bash -c 'link_compile "$0" "$1" "$2"' "$src" "$TS_BIN/ts/$name" "$log"
    else
        link_compile "$src" "$TS_BIN/ts/$name" "$log"
    fi
    rc=$?
    if [ $rc -ne 0 ]; then
        rm -f "$TS_BIN/ts/$name"
        $TS_PY tools/ops/native_checks_report.py result "$name" --log "$log" --rc "$rc" \
            --seconds "$(( $(date +%s) - t0 ))" --out-dir "$TS_OUT/results"
    fi
    echo "testsuite link $name rc=$rc $(( $(date +%s) - t0 ))s $(awk -F': *' '/Maximum resident/ {printf "peak %d MB", $2/1024}' "$log.time" 2> /dev/null)"
}
export -f link_compile link_unit

# no_library_row <name> <outdir>: the red result row of a linked check with no library to link (LNK_* set by link_env):
# every runner of these checks has or builds the column's library, so a missing one is a defect.
no_library_row() {
    local name=$1 out=$2
    echo "testsuite link: no lib$LNK_NAME in $LNK_DIR to link $name against (src/mojo_api/LINKING.md)" > "$out/logs/build-ts-$name.log"
    $PY tools/ops/native_checks_report.py result "$name" --log "$out/logs/build-ts-$name.log" --rc 2 --seconds 0 \
        --out-dir "$out/results"
}

# do_link <column> <bindir> <outdir> <list>: every linked check of <list> (`<name> <path>` lines) built at once up to
# the cores and memory; without a library each gets its result row (no_library_row).
do_link() {
    local column=$1 bindir=$2 out=$3 list=$4 n jobs start
    n=$(grep -c . "$list")
    [ "$n" -gt 0 ] || { echo "testsuite link: no linked check on the $column column"; return 0; }
    export TS_BIN="$bindir" TS_OUT="$out" TS_PY="$PY"
    if ! link_prepare "$column" "$bindir"; then
        echo "testsuite link: no lib$LNK_NAME in $LNK_DIR (MOJOLEARN_LIB_DIR / MOJOLEARN_LIB_NAME; build it with tools/ops/capi_build.sh, or NC_LINK_BUILD_LIB=1): the $n linked checks are red"
        while read -r name _; do
            no_library_row "$name" "$out"
        done < "$list"
        return 0
    fi
    . "$(dirname "$0")/box_cores_lib.sh"
    local cores avail_kb peak
    cores=$(alloc_cores)
    avail_kb=$(alloc_mem_kb)
    peak=${NC_TS_LINK_PEAK_MB:-3000}
    jobs=${NC_LINK_JOBS:-$(( ${avail_kb:-16777216} * 8 / 10 / (peak * 1024) ))}
    (( jobs > cores )) && jobs=$cores
    (( jobs < 1 )) && jobs=1
    echo "testsuite link: $n linked checks against $LNK_LIB, $jobs compiles at once ($cores cores; $peak MB budget each), no core compiled in"
    start=$(date +%s)
    xargs -P "$jobs" -n 2 bash -c 'link_unit "$0" "$1"' < "$list" | tee "$out/logs/testsuite-link-$column.txt"
    local failed
    failed=$(awk '{print $1}' "$list" | while read -r x; do [ -x "$bindir/ts/$x" ] || printf '%s ' "$x"; done)
    echo "testsuite link: $n linked checks built in $(( $(date +%s) - start ))s; failed to compile: ${failed:-none}"
}

# split_linked <list> <linked>: move the linked check files of <list> into <linked> (both `<name> <path>` lines).
split_linked() {
    local name path
    : > "$2"; : > "$1.core"
    while read -r name path; do
        [ -n "$name" ] || continue
        if is_linked "$path"; then echo "$name $path" >> "$2"; else echo "$name $path" >> "$1.core"; fi
    done < "$1"
    mv "$1.core" "$1"
}

# ---- THE UNIT FRONT FOR CHECKS (lane w44-unit-checks, 2026-12-13; tools/ops/check_overlay.py, native_testsuite_groups.py
# plan_front). `build` stages the check tree ($bindir/tsstage: src/'s Mojo files with the split library's stage written
# over them) and every core check compiles against it (-I $TS_TREE): its own imports and the front's resolver and seams,
# never every family; a program that reaches the split runtime (plan `units <id>`) runs from its run directory
# ($TS_BIN/tsu/<program>/: the program under the column's front library name beside links to the built units), so the other
# families run in the unit libraries the library build compiled. NC_TS_FORM=core keeps the whole-core form (every
# program against src/), until the front form is measured on a box.

# unit_form <id>: front or core (plan `form <id> core`, or no check tree: core)
unit_form() {
    if [ -n "${TS_TREE:-}" ] && ! grep -qx "form $1 core" "$TS_GEN/plan.txt"; then echo front; else echo core; fi
}
# unit_loads <id>: its program opens the built unit libraries at run time (plan `units <id>`), or <id> is a member of
# a group program that does (audit w46-build: a member of a group that failed to compile is compiled alone as `single
# <member>`, which has no `units` line of its own; run outside a run directory, core/split_unit.mojo `_split_locate`
# refused its file name and the check read red. A run directory serves any program, so the group's word is enough)
unit_loads() {
    [ -n "${TS_TREE:-}" ] || return 1
    awk -v i="$1" '$1 == "units" {u[$2] = 1} $1 == "group" {for (k = 3; k <= NF; k++) if ($k == i) g[$2] = 1}
        END {if (i in u) exit 0; for (x in g) if (x in u) exit 0; exit 1}' "$TS_GEN/plan.txt"
}
# front_lib <column>: TS_LIB_DIR and TS_LIB_FRONT, the built library a front program's run directory links (link_env's
# library: the linked checks' own) and the front's file name there (core/split_unit.mojo names the units from it)
front_lib() {
    link_env "$1"
    local ext=so; [ "$(uname -s)" = Darwin ] && ext=dylib
    TS_LIB_DIR=$LNK_DIR; TS_LIB_FRONT=lib$LNK_NAME.$ext
    export TS_LIB_DIR TS_LIB_FRONT
}
# write_wrapper <name> <program relative to bin/> <group id>: bin/ts/<name>, a wrapper running the program by
# its absolute path (a front program finds the units in the directory of the path it was started by, argv[0]: a path
# relative to a working directory a runner may change would lose them). Its NC_TS_DYLD_TRACE line: macOS takes every
# DYLD_ variable out of the environment of /bin/sh (System Integrity Protection), so `run`'s trace is asked for again here
write_wrapper() {
    printf '#!/bin/sh\n# %s runs program %s (tools/ops/native_testsuite_groups.py)\nexport MOJOLEARN_TS_FILE=%s\n[ -z "${NC_TS_DYLD_TRACE:-}" ] || export DYLD_PRINT_LIBRARIES=1 DYLD_PRINT_TO_FILE="$NC_TS_DYLD_TRACE"\nexec "$(cd "$(dirname "$0")/.." && pwd)/%s" "$@"\n' \
        "$1" "$3" "$1" "$2" > "$TS_BIN/ts/$1"
    chmod +x "$TS_BIN/ts/$1"
}
export -f unit_form unit_loads write_wrapper

# unit_ready <kind> <id>: a program that is built (compiled or copied from the cache) is runnable AT ONCE (lane
# w32-tools-audit, 2026-12-12; tools/ops/cpu_box_checks_job.sh THE CHECKS RUN AS THEIR PROGRAMS ARE BUILT): a group's
# members get their wrapper bin/ts/<name> now, and every name it serves is appended to TS_READY (one short line per
# program, an O_APPEND write: whole lines from compiles side by side). Before, the wrappers were written after the last
# compile and the box job dealt no check until build-cpu had ended: cpc1-0101 sat at 11 busy cores of 32 for its last
# programs with every built check waiting.
# A program that opens the built units (unit_loads) gets its run directory here, once, and its names go to
# TS_READY_LIB instead: they are runnable once the library is (the box job deals them when its library unit is done).
unit_ready() {
    local kind=$1 id=$2 members m exe ready=${TS_READY:-}
    exe=tsg/group_$id
    if unit_loads "$id"; then
        [ "$kind" = group ] || exe=tsg/single_$id
        # one run directory per program, named as its program in tsg/ (group_<k> or single_<name>: a group id and a
        # check name may be the same word, and the two programs must never share one front link)
        $TS_PY tools/ops/check_overlay.py rundir --program "$TS_BIN/$exe" --dir "$TS_BIN/tsu/${exe#tsg/}" \
            --lib-dir "$TS_LIB_DIR" --front "$TS_LIB_FRONT" > /dev/null \
            || { echo "testsuite: the run directory of $kind $id could not be made (tools/ops/check_overlay.py rundir)"; return 1; }
        exe=tsu/${exe#tsg/}/$TS_LIB_FRONT
        ready=${TS_READY_LIB:-}
    fi
    if [ "$kind" = group ]; then
        members=$(awk -v i="$id" '$1 == "group" && $2 == i {for (k = 3; k <= NF; k++) printf "%s ", $k}' "$TS_GEN/plan.txt")
        for m in $members; do write_wrapper "$m" "$exe" "$id"; done
    else
        members=$id
        unit_loads "$id" && write_wrapper "$id" "$exe" "$id"
    fi
    [ -z "$ready" ] || echo "$members" >> "$ready"
}
export -f unit_ready

# One compile of the build: `group <k>` (the generated driver of group k) or `single <name>` (the file alone). A
# single that fails writes its result row now, except a single KILLED FOR MEMORY on its first attempt (rc 137: below):
# native_testsuite_groups.py compile queues it once more at a higher reservation and passes `last` as $3. Run by
# native_testsuite_groups.py compile, so exported.
compile_unit() {
    local kind=$1 id=$2 last=${3:-} log src dst t0 rc tm key miss= form inc=src column=$TS_COLUMN
    t0=$(date +%s)
    form=$(unit_form "$id")
    if [ "$kind" = group ]; then
        log="$TS_OUT/logs/build-ts-group-$id.log"; dst="$TS_BIN/tsg/group_$id"; src="$TS_GEN/ts_group_$id.mojo"
    else
        log="$TS_OUT/logs/build-ts-$id.log"; dst="$TS_BIN/ts/$id"
        src="src/checks/native_tests/$id.mojo"; [ -f "$src" ] || src="src/checks/$id.mojo"
        [ -f "$src" ] || src="tests/native/$id.mojo"   # adapter-side native checks (lane SPLIT, 2026-12-05)
        [ -f "$src" ] || src="src/capi/tests/$id.mojo"   # the C layer's own checks (only src/capi imports capi)
        # a front single compiles its copy in the check tree; one that opens the units is linked into its run directory
        [ "$form" = front ] && case "$src" in src/*) src="$TS_TREE/${src#src/}" ;; esac
        unit_loads "$id" && dst="$TS_BIN/tsg/single_$id"
    fi
    # THE UNIT FRONT FOR CHECKS (above): the check tree is the import root; its compiles are recorded apart (the same
    # members cost far less than whole-core: native_testsuite_groups.py FrontRecord)
    [ "$form" = front ] && inc=$TS_TREE && column=$TS_COLUMN/front
    tm="$log.time"
    # a program whose inputs did not change is copied from NC_TS_CACHE (tools/ops/native_testsuite_cache.py: the key
    # is every source file it imports, the flags and the toolchain); TS_KEYS is empty when there is no cache
    key=""
    [ -s "${TS_KEYS:-}" ] && key=$(awk -v k="$kind" -v i="$id" '$1 == k && $2 == i {print $3; exit}' "$TS_KEYS")
    if [ -n "$key" ] && $TS_PY tools/ops/native_testsuite_cache.py get "$key" "$dst" --fields "$TS_GEN/keys" > "$log.get" 2>&1; then
        mv "$log.get" "$log"
        local from=local; grep -q '^native_testsuite_cache: R2 hit' "$log" && from=r2
        echo "reused from NC_TS_CACHE ($from), key $key" >> "$log"
        unit_ready "$kind" "$id"
        echo "testsuite build $kind $id reused ${key:0:12} from $from $(( $(date +%s) - t0 ))s"
        return 0
    fi
    local t1 kb members
    t1=$(date +%s)
    if [ -x /usr/bin/time ] && /usr/bin/time -v true > /dev/null 2>&1; then
        /usr/bin/time -v -o "$tm" pixi run mojo build $TS_FLAGS -I "$inc" -I . -I "$TS_GEN" -o "$dst" "$src" > "$log" 2>&1
    else
        pixi run mojo build $TS_FLAGS -I "$inc" -I . -I "$TS_GEN" -o "$dst" "$src" > "$log" 2>&1
    fi
    rc=$?
    # THE RECORD OF COMPILES (tools/ops/native_testsuite_groups.py PROGRAMS SIZED FOR WALL TIME): a program that
    # compiled, its compile seconds (the cache lookup left out), peak kB and members, one line appended to TS_COSTS (the
    # box's file beside NC_TS_CACHE), from which the next plans size the programs
    if [ $rc -eq 0 ] && [ -n "${TS_COSTS:-}" ]; then
        kb=$(awk -F': *' '/Maximum resident/ {print $2}' "$tm" 2> /dev/null)
        members=$id
        [ "$kind" = group ] && members=$(awk -v i="$id" '$1 == "group" && $2 == i {for (k = 3; k <= NF; k++) printf "%s%s", (k > 3 ? "," : ""), $k}' "$TS_GEN/plan.txt")
        [ -n "$kb" ] && [ -n "$members" ] && printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$column" "$kind" "$id" \
            "$(( $(date +%s) - t1 ))" "$kb" "$members" >> "$TS_COSTS"
    fi
    # the lookup's lines (the miss report: the nearest stored key and the first differing field) stay in the log
    if [ -f "$log.get" ]; then cat "$log.get" >> "$log"; miss=$(grep -m 1 '^native_testsuite_cache: R2 miss report:' "$log.get"); rm -f "$log.get"; fi
    [ -n "${miss:-}" ] && echo "testsuite build $kind $id ${miss#native_testsuite_cache: }"
    [ $rc -eq 0 ] && [ -n "$key" ] && $TS_PY tools/ops/native_testsuite_cache.py put "$key" "$dst" --fields "$TS_GEN/keys" >> "$log" 2>&1
    [ $rc -eq 0 ] && unit_ready "$kind" "$id"
    # A COMPILE KILLED FOR MEMORY (audit of the per-member peaks, 2026-12-15): SIGKILL (rc 137, or /usr/bin/time's
    # "Command terminated by signal 9"), which no tool of ours sends a compile; on a box it is the kernel's out-of-memory
    # killer when the compiles' real use outgrew their reservations (native_testsuite_groups.py FrontRecord.estimate
    # takes a member's smallest program peak). It says nothing about the check: the log says so
    # (native_checks_report.py OUT OF MEMORY: not run, never failed, run again by the next job), the unit's line ends
    # `killed for memory`, and a single's first kill writes no row (native_testsuite_groups.py compile retries it once
    # at twice its reservation and passes `last`).
    local killed=""
    if [ $rc -ne 0 ] && { [ $rc -eq 137 ] || grep -q 'Command terminated by signal 9' "$tm" 2> /dev/null; }; then
        killed=yes
        echo "OUT OF MEMORY: error: the compile was killed (rc $rc, SIGKILL: the out-of-memory killer; $kind $id${last:+, its second attempt})" >> "$log"
    fi
    if [ $rc -ne 0 ]; then
        rm -f "$dst"
        [ "$kind" = single ] && { [ -z "$killed" ] || [ -n "$last" ]; } \
            && $TS_PY tools/ops/native_checks_report.py result "$id" --log "$log" --rc "$rc" \
            --seconds "$(( $(date +%s) - t0 ))" --out-dir "$TS_OUT/results"
    fi
    echo "testsuite build $kind $id rc=$rc $(( $(date +%s) - t0 ))s $(awk -F': *' '/Maximum resident/ {printf "peak %d MB", $2/1024}' "$tm" 2> /dev/null)${killed:+ killed for memory}"
}
export -f compile_unit

case "$cmd" in
flags)
    # the compile flags of a column's check programs exactly as `build` passes them (TS_FLAGS: the reuse keys' `args`);
    # tools/ops/cpu_box_checks_job.sh keys the verdicts with them (one definition, column_flags)
    column_flags "${2:?flags <column>}" || exit 2
    echo "-j ${MOJOLEARN_COMPILE_JOBS:-1} $TS_DEFINES $TS_TARGET"
    exit 0 ;;
lib)
    # the column's C library as the checks open it: its target (capi_build.sh --target), directory and front file
    # name, one line (lib_target, front_lib: the one definition; tools/ops/native_fault_runner.py reads it)
    front_lib "${2:?lib <column>}"
    echo "$(lib_target "$2") $TS_LIB_DIR $TS_LIB_FRONT"
    exit 0 ;;
is)
    # checks/native_tests/<name>.mojo, or a standalone check at the top of checks/ (lane ts-b9, 2026-11-22), or an
    # adapter-side native check in tests/native/ (lane SPLIT, 2026-12-05), or the C layer's own in src/capi/tests/
    for f in "src/checks/native_tests/${2:?is <name>}.mojo" "src/checks/$2.mojo" "tests/native/$2.mojo" \
             "src/capi/tests/$2.mojo"; do
        head -n 3 "$f" 2> /dev/null | sed -n 2,3p | grep -qE '^# native-check:( (cpu|gpu))+[[:space:]]*$' && exit 0
    done
    exit 1 ;;
build)
    column=${2:?build <column> <bindir> <outdir>}; bindir=${3:?}; out=${4:?}
    mkdir -p "$bindir/ts" "$bindir/tsg" "$out/results" "$out/logs"
    case "$bindir" in /*) ;; *) bindir="$PWD/$bindir" ;; esac
    prepare "$out/logs" || exit 2
    column_flags "$column" || exit 2
    list="$out/logs/testsuite-$column.txt"
    $PY tools/ops/native_checks_report.py testsuite --column "$column" --filter "${IN_FILTER:-*}" \
        ${IN_FILTER_FILE:+--filter-file "$IN_FILTER_FILE"} > "$list" || exit 2
    # the linked checks (header) leave the group plan; they are built by do_link below (or by `link`, NC_LINK_IN_BUILD=0)
    linked="$out/logs/testsuite-linked-$column.txt"
    split_linked "$list" "$linked"
    # $list is what this run builds and runs, and only it is planned (tools/ops/native_testsuite_groups.py ONLY THE
    # SELECTED CHECKS ARE PLANNED; removed 2026-12-12, lane w30-groups: the plan over every check of the column,
    # testsuite-all-<column>.txt, which built a selected check's whole group)
    link_after() { [ "${NC_LINK_IN_BUILD:-1}" = 0 ] || do_link "$column" "$bindir" "$out" "$linked"; }
    n=$(grep -c . "$list")
    [ "$n" -gt 0 ] || { echo "testsuite: no core-compiled TestSuite file on the $column column"; link_after; exit 0; }
    # Cores are the ALLOCATION (cgroup quota), never the host's visible CPUs: on the L40S nproc says 128 on a 14-core
    # pod, 44 compiles started at once, forks failed ("Resource temporarily unavailable") and every pixi hung
    # (nvc1-0003, 2026-11-22). Same helper the other box jobs use.
    . "$(dirname "$0")/box_cores_lib.sh"
    cores=$(alloc_cores)
    # (the concurrent compiles: the cores, each admitted by its measured peak in native_testsuite_groups.py compile;
    # NC_TS_JOBS caps them. Removed 2026-12-12, lane w30-groups: compile_slots, a fixed count from one assumed peak
    # per group, NC_TS_GROUP_PEAK_MB 7500 / 13500, and per file alone, NC_TS_PEAK_MB 1200, both read once at start)
    jobs=${NC_TS_JOBS:-$cores}
    gen="$bindir/tsgen"
    # the box's record of compiles (native_testsuite_groups.py PROGRAMS SIZED FOR WALL TIME), beside the program cache
    # so it outlives the job; NC_TS_COSTS= (empty) plans from the defaults and records nothing
    export TS_COSTS=${NC_TS_COSTS-${NC_TS_CACHE:+$NC_TS_CACHE/compile-costs.tsv}} TS_COLUMN=$column
    [ -z "$TS_COSTS" ] || mkdir -p "$(dirname "$TS_COSTS")"
    # THE UNIT FRONT FOR CHECKS (header of unit_form): the check tree, staged once per build (seconds: file copies and
    # capi_split.py's own stage, the library build's, which this does not edit), and the library the front programs
    # run beside (front_lib); NC_TS_FORM=core plans every program whole-core as before
    # A front program that opens the units needs the column's built library at run time: when there is none, none is
    # built here (NC_LINK_BUILD_LIB=1) and the caller does not build it before the runs (NC_TS_LIB_LATER=1: the CPU box
    # job's lib-cpu / libcore-cpu units), every program is whole-core as before (audit w46-build: the device column's
    # job without NC_LINK_BUILD_LIB ran these checks whole-core before the unit front, and would have run none)
    # ONE FORM PER JOB (lane w48-finish, wave46-cross item 1): a caller that keys verdicts (tools/ops/cpu_box_checks_job.sh,
    # before `verdict_table.py keys`) decides the form and exports NC_TS_FORM; the build uses that form and never a
    # different one (the keys read NC_TS_FORM: a fallback here recorded front-form keys for a whole-core run). An exported
    # front form with no library there or coming is refused, rc 2, never silently changed. Only a caller that exported
    # no form (the device column's job, a laptop run) gets the fallback, and it is exported so compile_unit, the program
    # cache keys and `one` all read the same form.
    TS_TREE=""
    front_lib "$column"
    form=${NC_TS_FORM:-front}
    if [ "$form" != core ] && [ -z "$LNK_LIB" ] && [ "${NC_LINK_BUILD_LIB:-0}" != 1 ] && [ "${NC_TS_LIB_LATER:-0}" != 1 ]; then
        if [ -n "${NC_TS_FORM:-}" ]; then
            echo "testsuite: REFUSED: the caller decided the form NC_TS_FORM=$NC_TS_FORM, but there is no lib$LNK_NAME in $LNK_DIR and none is built for this run (NC_LINK_BUILD_LIB=1, NC_TS_LIB_LATER=1): the keys were computed for that form, so no program is built in another"
            exit 2
        fi
        echo "testsuite: no lib$LNK_NAME in $LNK_DIR and none is built for this run (NC_LINK_BUILD_LIB=1, NC_TS_LIB_LATER=1): every program whole-core (NC_TS_FORM=core)"
        form=core
    fi
    export NC_TS_FORM=$form
    echo "testsuite: form $form ($([ "$form" = core ] && echo 'every family compiled into each program' || echo "the unit front, beside lib$LNK_NAME in $LNK_DIR"))"
    if [ "$form" != core ]; then
        TS_TREE="$bindir/tsstage"
        $PY tools/ops/check_overlay.py stage --dest "$TS_TREE" > "$out/logs/testsuite-stage-$column.log" 2>&1 \
            || { echo "testsuite: the check tree could not be staged (logs/testsuite-stage-$column.log)"; exit 2; }
    fi
    export TS_TREE
    $PY tools/ops/native_testsuite_groups.py plan --column "$column" --list "$list" --gen "$gen" \
        --costs "$TS_COSTS" --cores "$cores" ${TS_TREE:+--tree "$TS_TREE" --lib-peaks "${NC_TS_LIB_PEAKS:-$TS_LIB_DIR/peaks.tsv}"} \
        > "$out/logs/testsuite-plan-$column.txt" 2> "$out/logs/testsuite-plan-$column.err" \
        || { echo "testsuite: group plan failed (logs/testsuite-plan-$column.err):"
             tail -n 20 "$out/logs/testsuite-plan-$column.err" | sed 's/^/testsuite: group plan failed: /'; exit 2; }
    # the planner's notes on stderr stay in the build log (a refusal names the dropped, doubled or invented checks: native_testsuite_groups.finish_plan)
    [ ! -s "$out/logs/testsuite-plan-$column.err" ] || tail -n 20 "$out/logs/testsuite-plan-$column.err" | sed 's/^/testsuite plan: /'
    ng=$(grep -c '^group ' "$gen/plan.txt"); ns=$(grep -c '^single ' "$gen/plan.txt")
    echo "testsuite: building $n selected files on the $column column as $ng group programs (by product unit, each under $(grep -m 1 -o 'TARGET_SECONDS = [0-9]*' tools/ops/native_testsuite_groups.py | grep -o '[0-9]*$') s estimated, selected checks only) and $ns single files, up to $jobs compiles at once ($cores cores), each admitted by its measured peak"
    # the memory plan (native_testsuite_groups.py MEMORY-BOUND CHECKS): the checks whose peak is above the memory per core
    # share programs so that as many compile at once as the memory holds
    grep '^memory ' "$gen/plan.txt" | while read -r _ budget bound nb np wall; do
        echo "testsuite: memory $(( budget / 1048576 )) GiB for $cores cores; $nb memory-bound checks (peak above $(( bound / 1024 )) MB) in $np programs; the plan's simulated compile wall time ${wall}s"
    done
    grep '^slow ' "$gen/plan.txt" | while read -r _ s secs how; do
        echo "testsuite: $s compiles alone in about ${secs}s ($how), over the target: the wall time is at least that"
    done
    # ONE COMPILER THREAD PER UNIT (AGENTS.md "Compiles", Andrew 2026-12-06; bindings/compile_jobs.sh): every group's
    # `mojo build` runs `-j 1` (MOJOLEARN_COMPILE_JOBS overrides; mojo's default is every thread) and `$jobs` groups
    # compile at once. The `-j` is in TS_FLAGS, so it is in every reuse key (native_testsuite_cache.py `args`): a
    # program built at another thread count is never reused.
    TS_CJ=${MOJOLEARN_COMPILE_JOBS:-1}
    echo "testsuite: $jobs unit(s) at once x $TS_CJ compiler thread(s) per unit"
    export TS_BIN="$bindir" TS_OUT="$out" TS_PY="$PY" TS_FLAGS="-j $TS_CJ $TS_DEFINES $TS_TARGET" TS_GEN="$gen"
    # the names whose program is built, as each is (unit_ready), and the compiles' running count (cmd_compile --state):
    # read by tools/ops/cpu_box_checks_job.sh, which runs those checks while the rest compile
    export TS_READY="$out/logs/testsuite-ready-$column.txt"; : > "$TS_READY"
    # the programs that open the built units: runnable once the library is (unit_ready)
    export TS_READY_LIB="$out/logs/testsuite-ready-lib-$column.txt"; : > "$TS_READY_LIB"
    if [ -n "$TS_TREE" ]; then
        echo "testsuite: THE UNIT FRONT: $(grep -c '^form .* front$' "$gen/plan.txt") programs against the check tree $TS_TREE ($(grep -c '^units ' "$gen/plan.txt") of them run beside the built units in $TS_LIB_DIR as $TS_LIB_FRONT), $(grep -c '^form .* core$' "$gen/plan.txt") whole-core: $(grep '^single .* whole-core:' "$gen/plan.txt" | cut -d' ' -f2 | tr '\n' ' ')"
    fi
    TS_STATE="$out/logs/testsuite-compile-state-$column.txt"
    # NC_TS_CACHE (a directory on the box; unset = every program compiles): one key per planned unit. A failure to
    # key is not a build failure: the units compile.
    export TS_KEYS=""
    if [ -n "${NC_TS_CACHE:-}" ]; then
        if $PY tools/ops/native_testsuite_cache.py keys --column "$column" --gen "$gen" --flags "$TS_FLAGS" \
                > "$gen/keys.txt" 2> "$out/logs/testsuite-keys-$column.log"; then
            TS_KEYS="$gen/keys.txt"
            echo "testsuite: reuse from $NC_TS_CACHE ($(grep -c . "$gen/keys.txt") of $(( ng + ns )) units keyed)"
        else
            echo "testsuite: no reuse, the keys failed (logs/testsuite-keys-$column.log): $(tail -n 1 "$out/logs/testsuite-keys-$column.log")"
        fi
    fi
    start=$(date +%s)
    # THE LIBRARY IS RED (lane w590; native_testsuite_groups.py LibraryRed): NC_TS_LIB_RED names the file the box job
    # writes when a library unit failed; the programs that could not run are taken off the queue and their members
    # listed in TS_SKIPPED_LIB (the box job reports them NOT RUN, never failed)
    TS_SKIPPED_LIB="$out/logs/testsuite-skipped-lib-$column.txt"; : > "$TS_SKIPPED_LIB"
    # every group and every planned single side by side (independent compiles; native_testsuite_groups.py cmd_compile:
    # longest first, up to the cores, each admitted by its measured peak through the box's memory gate, busy cores of
    # total every minute)
    $PY tools/ops/native_testsuite_groups.py compile --gen "$gen" --cores "$cores" --workers "$jobs" --state "$TS_STATE" \
        ${NC_TS_LIB_RED:+--lib-red "$NC_TS_LIB_RED"} --skipped "$TS_SKIPPED_LIB" \
        | tee "$out/logs/testsuite-units-$column.txt"
    sched_rc=${PIPESTATUS[0]}  # (the scheduler's own error, not a compile's: the build ends red, below)
    # a group that did not compile: its files compiled one at a time IN THE SAME PASS, queued the moment the group failed
    # (native_testsuite_groups.py cmd_compile, w34-tools 2026-12-12: the second pass after the whole first one left the
    # box at 25 falling to 1 busy core of 32 for an hour in job cpc1-0101), so each failing file has its own red row.
    # The list below is the record of those files (every member is a selected file: only selected checks are planned).
    : > "$out/logs/testsuite-regroup-$column.txt"
    while read -r _ k members; do
        [ -x "$bindir/tsg/group_$k" ] && continue
        printf 'single %s\n' $members >> "$out/logs/testsuite-regroup-$column.txt"
    done < <(grep '^group ' "$gen/plan.txt")
    # (their compile lines are in testsuite-units-<column>.txt with the rest; this file stays for the readers of it)
    : > "$out/logs/testsuite-units-regroup-$column.txt"
    # (bin/ts/<name>, the group members' wrappers, are written by unit_ready as each program is built; singles are
    # their own binary there already)
    # the front programs that open the units need the column's library at run time, as the linked checks do: built
    # here when NC_LINK_BUILD_LIB=1 and it is missing (link_prepare), else named (their checks read NOT RUN without it:
    # `run`)
    if grep -q '^units ' "$gen/plan.txt"; then
        link_env "$column"
        # (audit w73a-cpu-beside: also when the column's library is there, so the CPU column's library a device
        # column's front programs open for device='cpu' is built beside it; link_prepare builds only what is absent)
        if [ "${NC_LINK_BUILD_LIB:-0}" = 1 ]; then link_prepare "$column" "$bindir"; link_env "$column"; fi
        [ -n "$LNK_LIB" ] || echo "testsuite: no lib$LNK_NAME in $LNK_DIR yet: the $(grep -c '^units ' "$gen/plan.txt") front programs that open the built units run once it is there"
    fi
    link_after
    # (a file taken off the queue because the library is red was not compiled: it is not a compile failure)
    failed=$(awk '{print $1}' "$list" | while read -r x; do [ -x "$bindir/ts/$x" ] || grep -qx -F "$x" "$TS_SKIPPED_LIB" || printf '%s ' "$x"; done)
    regrouped=$(awk '{print $2}' "$out/logs/testsuite-regroup-$column.txt" | wc -l)
    echo "testsuite: $n files built in $(( $(date +%s) - start ))s ($ng groups, $ns planned singles, $regrouped files of failed groups rebuilt alone, $(grep -c ' reused ' "$out/logs/testsuite-units-$column.txt") units reused from the cache); failed to compile: ${failed:-none}; not compiled, the library red: $(grep -c . "$TS_SKIPPED_LIB")"
    # THE CACHE IN ONE LINE (rel-fix-1, 2026-11-26), the last line of the build: units planned, keyed, hits (from the
    # box's directory, from R2), misses (keyed units that compiled), compiles (every `mojo build` this build ran,
    # failed groups' files included) and R2 uploads. A second box proving the R2 path reads hits=N r2=N compiles=0.
    units_f="$out/logs/testsuite-units-$column.txt"; regroup_f="$out/logs/testsuite-units-regroup-$column.txt"
    keyed=0; [ -s "${TS_KEYS:-}" ] && keyed=$(grep -c . "$TS_KEYS")
    hl=$(grep -c ' reused .* from local ' "$units_f"); hr=$(grep -c ' reused .* from r2 ' "$units_f")
    compiles=$(cat "$units_f" "$regroup_f" | grep -c ' rc=')
    uploads=$(cat "$out"/logs/build-ts-*.log 2> /dev/null | grep -c '^native_testsuite_cache: R2 uploaded')
    echo "testsuite cache: column=$column units=$(( ng + ns )) keyed=$keyed hits=$(( hl + hr )) local=$hl r2=$hr misses=$(( keyed - hl - hr )) compiles=$compiles uploads=$uploads"
    [ "$sched_rc" = 0 ] || { echo "testsuite: the compile scheduler stopped (rc $sched_rc): this build is red"; exit 1; }
    exit 0 ;;
place)
    # (header) the run directories of programs built elsewhere; seconds: one hard link and a few symbolic links each
    column=${2:?place <column> <bindir>}; bindir=${3:?}
    case "$bindir" in /*) ;; *) bindir="$PWD/$bindir" ;; esac
    front_lib "$column"
    [ -n "$LNK_LIB" ] || { echo "testsuite place: no lib$LNK_NAME in $LNK_DIR for the programs of $bindir to run beside"; exit 2; }
    placed=" "; bad=0
    for w in "$bindir"/ts/*; do
        head -c 2 "$w" 2> /dev/null | grep -q '^#!' || continue      # a program of its own opens no unit
        prog=$(grep -oE '/tsu/[A-Za-z0-9_-]+/' "$w" | head -n 1); prog=${prog#/tsu/}; prog=${prog%/}
        [ -n "$prog" ] || continue
        case "$placed" in *" $prog "*) continue ;; esac
        placed="$placed$prog "
        $PY tools/ops/check_overlay.py rundir --program "$bindir/tsg/$prog" --dir "$bindir/tsu/$prog" \
            --lib-dir "$TS_LIB_DIR" --front "$TS_LIB_FRONT" > /dev/null \
            || { echo "testsuite place: no run directory for $prog (tools/ops/check_overlay.py rundir)"; bad=1; }
    done
    echo "testsuite place: $(wc -w <<< "$placed" | tr -d ' ') programs beside $TS_LIB_FRONT of $TS_LIB_DIR"
    [ "$bad" = 0 ] || exit 1
    exit 0 ;;
link)
    column=${2:?link <column> <bindir> <outdir>}; bindir=${3:?}; out=${4:?}
    mkdir -p "$bindir/ts" "$out/results" "$out/logs"
    case "$bindir" in /*) ;; *) bindir="$PWD/$bindir" ;; esac
    column_flags "$column" || exit 2
    list="$out/logs/testsuite-link-all-$column.txt"
    $PY tools/ops/native_checks_report.py testsuite --column "$column" --filter "${IN_FILTER:-*}" \
        ${IN_FILTER_FILE:+--filter-file "$IN_FILTER_FILE"} > "$list" || exit 2
    linked="$out/logs/testsuite-linked-$column.txt"
    split_linked "$list" "$linked"
    do_link "$column" "$bindir" "$out" "$linked"
    exit 0 ;;
program)
    # program <column> <src> <out> (lane w507): ONE linked program that is no check (tests/native/cross_vendor_once.mojo,
    # the one-time cross-vendor test's), compiled exactly as a linked check is (link_prepare, link_compile: the
    # column's library in MOJOLEARN_LIB_DIR, no core compiled in); exit 0 when it built, 1 when its compile failed
    # (the log's first errors printed), 2 when the column has no library to link
    column=${2:?program <column> <src> <out>}; src=${3:?program <column> <src> <out>}; dst=${4:?program <column> <src> <out>}
    [ -f "$src" ] && is_linked "$src" || { echo "program: $src is not a linked program (it imports no mojo_api)"; exit 2; }
    work=$(dirname "$dst"); mkdir -p "$work/logs"
    case "$work" in /*) wabs=$work ;; *) wabs="$PWD/$work" ;; esac
    export TS_OUT="$wabs"
    prepare "$wabs/logs" || exit 2
    column_flags "$column" || exit 2
    link_prepare "$column" "$wabs" || { echo "program: no lib$LNK_NAME in $LNK_DIR to link against"; exit 2; }
    if ! link_compile "$src" "$dst" "$wabs/logs/build-$(basename "$dst").log"; then
        echo "program: compile failed ($wabs/logs/build-$(basename "$dst").log)"
        grep -m 5 -A 6 'error' "$wabs/logs/build-$(basename "$dst").log"; exit 1
    fi
    echo "program: $dst built against $LNK_LIB"
    exit 0 ;;
one)
    column=${2:?one <column> [-D DEFINE ...] <name> [<name> ...]}; shift 2
    extra=""; names=()
    while [ $# -gt 0 ]; do
        case "$1" in -D) extra="$extra -D ${2:?-D needs a define}"; shift 2 ;; *) names+=("$1"); shift ;; esac
    done
    [ "${#names[@]}" -gt 0 ] || { echo "one: name at least one TestSuite file"; exit 2; }
    work=${NC_ONE_DIR:-build/native-one}; mkdir -p "$work"
    prepare "$work" || exit 2
    column_flags "$column" || exit 2
    worst=0
    for name in "${names[@]}"; do
        src=""
        for f in "src/checks/native_tests/$name.mojo" "src/checks/$name.mojo" "tests/native/$name.mojo" \
                 "src/capi/tests/$name.mojo"; do [ -f "$f" ] && src=$f && break; done
        [ -n "$src" ] || { echo "no TestSuite file named $name"; worst=2; continue; }
        if is_linked "$src"; then
            # a linked check (header): no core define, the job's library linked
            export TS_OUT="$work"; mkdir -p "$work/logs"
            case "$work" in /*) wabs=$work ;; *) wabs="$PWD/$work" ;; esac
            link_prepare "$column" "$wabs" || { echo "$name: no lib$LNK_NAME in $LNK_DIR to link against"; worst=2; continue; }
            if ! link_compile "$src" "$work/$name" "$work/build-$name.log"; then
                echo "$name: compile failed ($work/build-$name.log)"; grep -m 5 -A 6 'error' "$work/build-$name.log"; worst=1; continue
            fi
            # the library it loads must be this checkout's (`run`: A LINKED CHECK)
            if ! why=$($PY tools/ops/check_overlay.py libkeys --lib-dir "$LNK_DIR" --front "${LNK_LIB##*/}" \
                    --target "$(lib_target "$column")" --mode "$TS_MODE" --cache "$wabs/.libkeys.json" 2>&1); then
                echo "$name: NOT RUN: the library in $LNK_DIR is not this checkout's: ${why:-the key check failed}"
                worst=2; continue
            fi
            # and the CPU column's library beside it, for device='cpu' (`run`: A LINKED CHECK)
            if ! why=$(host_beside_why "$column" "$wabs/.libkeys-host.json"); then
                echo "$name: NOT RUN: the CPU column's library in $LNK_DIR (device='cpu') is not this checkout's: $why"
                worst=2; continue
            fi
            LD_LIBRARY_PATH="$LNK_DIR:$LNK_RT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" pixi run "$work/$name" || worst=1
            continue
        fi
        # THE UNIT FRONT FOR CHECKS (header of unit_form): against the check tree, beside the column's built units when
        # it opens them; whole-core with a -D define (a define reaches the program, never the built units), with
        # NC_TS_FORM=core, or for a check native_testsuite_groups.py names whole-core on this column
        inc=src; tsrc=$src; exe="$work/$name"; loads=0
        if [ -z "$extra" ] && [ "${NC_TS_FORM:-front}" != core ] \
                && ! $PY tools/ops/native_testsuite_groups.py whole-core --column "$column" --name "$name" --file "$src" > /dev/null; then
            if [ -z "${one_tree:-}" ]; then
                one_tree="$work/tsstage"
                $PY tools/ops/check_overlay.py stage --dest "$one_tree" > "$work/stage.log" 2>&1 \
                    || { echo "one: the check tree could not be staged ($work/stage.log)"; exit 2; }
            fi
            inc=$one_tree; case "$src" in src/*) tsrc="$one_tree/${src#src/}" ;; esac
            $PY tools/ops/check_overlay.py reaches --tree "$one_tree" "$src" && loads=1
        fi
        export TS_OUT="$work"; mkdir -p "$work/logs"
        case "$work" in /*) wabs=$work ;; *) wabs="$PWD/$work" ;; esac
        # it opens the built units: the column's library first (built when NC_LINK_BUILD_LIB=1); with none, the check
        # runs whole-core, the old form, rather than not at all (audit w46-build: `one` ran every check before the front)
        if [ "$loads" = 1 ] && ! link_prepare "$column" "$wabs"; then
            echo "$name: opens the built units and there is no lib$LNK_NAME in $LNK_DIR (NC_LINK_BUILD_LIB=1 builds it): compiled whole-core"
            inc=src; tsrc=$src; loads=0
        fi
        if ! pixi run mojo build -j "${MOJOLEARN_COMPILE_JOBS:-1}" $TS_DEFINES $extra $TS_TARGET -I "$inc" -I . -o "$work/$name" "$tsrc" > "$work/build-$name.log" 2>&1; then
            echo "$name: compile failed ($work/build-$name.log)"; grep -m 5 -A 6 'error' "$work/build-$name.log"; worst=1; continue
        fi
        if [ "$loads" = 1 ]; then
            front_lib "$column"
            exe=$($PY tools/ops/check_overlay.py rundir --program "$work/$name" --dir "$wabs/tsu/single_$name" \
                  --lib-dir "$TS_LIB_DIR" --front "$TS_LIB_FRONT") || { echo "$name: no run directory"; worst=2; continue; }
            # the units must be this checkout's (`run`: THE LIBRARY'S KEYS)
            if ! why=$($PY tools/ops/check_overlay.py libkeys --lib-dir "$TS_LIB_DIR" --front "$TS_LIB_FRONT" \
                    --target "$(lib_target "$column")" --mode "$TS_MODE" --cache "$wabs/tsu/.libkeys.json" 2>&1); then
                echo "$name: NOT RUN: the built units in $TS_LIB_DIR are not this checkout's: ${why:-the key check failed}"
                worst=2; continue
            fi
            # and the CPU column's library its run directory links for device='cpu' (`run`: THE LIBRARY'S KEYS)
            if ! why=$(host_beside_why "$column" "$wabs/tsu/.libkeys-host.json"); then
                echo "$name: NOT RUN: the CPU column's library in $LNK_DIR (device='cpu') is not this checkout's: $why"
                worst=2; continue
            fi
            LD_LIBRARY_PATH="$LNK_DIR:$LNK_RT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" pixi run "$exe" || worst=1
            continue
        fi
        pixi run "$exe" || worst=1
    done
    exit "$worst" ;;
run)
    column=${2:?run <column> <bindir> <outdir> <name>}; bindir=${3:?}; out=${4:?}; name=${5:?}
    mkdir -p "$out/results" "$out/logs"
    bin="$bindir/ts/$name"
    case "$bin" in /*) ;; *) bin="./$bin" ;; esac
    log="$out/logs/$name.log"
    # a program copied or downloaded without its exec bits (an R2 or cache copy): restore them, the wrapper's group too
    if [ -f "$bin" ] && [ ! -x "$bin" ]; then
        chmod +x "$bin" "$(dirname "$bin")"/../tsg/* 2> /dev/null   # (a run directory's program is a hard link of one)
    fi
    if [ ! -x "$bin" ]; then
        # the build wrote this check's result (its compile errors); without one the check reads MISSING
        [ -f "$out/results/$name.txt" ] && echo "$name: no binary (compile failed, result kept)" && exit 0
        echo "$name: no binary and no build result" > "$log"
        $PY tools/ops/native_checks_report.py result "$name" --log "$log" --rc 2 --seconds 0 --out-dir "$out/results"
        exit 0
    fi
    limit=${IN_TIMEOUT:-900}
    start=$(date +%s)
    # where a failing check keeps its scratch files (beside its log, so the job's results carry them; a release check's
    # recorded reference: release_common.mojo record mode)
    export NC_CHECK_KEEP="$out/logs/$name.kept"; rm -rf "$NC_CHECK_KEEP"
    # a program reused from NC_TS_CACHE was linked in another checkout and its runpath names that checkout's
    # toolchain: this checkout's comes first (the same toolchain, it is in the key; no effect on a fresh build)
    [ -d "$PWD/.pixi/envs/default/lib" ] && export LD_LIBRARY_PATH="$PWD/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # a linked check (header) loads the job's library and the Mojo runtime beside it: both named first, as the
    # adapters' runs name them (src/mojo_api/LINKING.md); its two rpaths are those directories (allowed below)
    link_env "$column"
    export LD_LIBRARY_PATH="$LNK_DIR:$LNK_RT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # THAT HOLDS ONLY FOR DT_RUNPATH (rel-fix-1, review of 3423ae229e..8f0d9a9642 item 6): the loader searches a
    # DT_RPATH BEFORE LD_LIBRARY_PATH, so a program linked with an RPATH would load the libraries of the checkout that
    # built it. `mojo build` writes a RUNPATH (measured for the bindings, tools/development_build.py group_fields), and
    # a core-compiled program's link flags are only TS_FLAGS (defines and target): nothing asks for old dtags. A linked
    # check asks for them (--disable-new-dtags, header) and its two rpaths are the job's library and runtime
    # directories, allowed by name. Any other RPATH outside this checkout (a member's wrapper is resolved to its group
    # program) is refused here rather than run against another checkout's libraries.
    prog=$bin
    if head -c 2 "$prog" 2> /dev/null | grep -q '^#!'; then
        # the group program, or a front program's run-directory link (THE UNIT FRONT FOR CHECKS: tsu/<id>/<front name>)
        g=$(grep -oE 'ts[gu]/[A-Za-z0-9_./-]*' "$prog" | head -n 1); [ -n "$g" ] && prog="$(dirname "$bin")/../$g"
    fi
    # A program that opens the built units (its run directory, tsu/) runs only beside them: a unit link whose library
    # is not there (the column's library not built, or its build failed) leaves the check NOT RUN with the reason in
    # its log and no result row (it reads MISSING: never red as a failure of the check, never green; audit w46-build)
    case "$prog" in
        */tsu/*)
            nolib=""
            # this front's units only (their names end in its suffix, core/split_unit.mojo `_split_locate`): on a device
            # column the run directory also links the CPU column's front and units for device='cpu'
            # (check_overlay.py run_dir), which may be absent; they are the guard's below (host_beside_why)
            fsuffix=${prog##*/}; fsuffix=${fsuffix#libmojolearn_core}
            for l in "$(dirname "$prog")"/libmojolearn_unit_*"$fsuffix"; do [ -e "$l" ] || nolib="$nolib ${l##*/}"; done
            if [ -n "$nolib" ]; then
                echo "$name: NOT RUN: it opens the built unit libraries and these are not built in $LNK_DIR:$nolib" > "$log"
                echo "$name not run (the built units are missing in $LNK_DIR)"
                exit 0
            fi
            # THE LIBRARY'S KEYS (lane w48-finish, w46-build doubt 1): the units must be the ones this checkout's library
            # key names (tools/ops/check_overlay.py library_keys_verdict: the library's build-keys.json or
            # <front>.unit-keys.json against this checkout's unit keys, NC_TS_UNIT_KEYS when the job computed them;
            # once per library state for the whole bin directory). A stale directory or an experiment arm's build
            # leaves the check NOT RUN with the reason, never a verdict recorded under a key its units do not hold.
            if ! candidate_lib && ! why=$($PY tools/ops/check_overlay.py libkeys --lib-dir "$LNK_DIR" --front "${prog##*/}" \
                    --target "$(lib_target "$column")" --mode "$TS_MODE" --cache "$(dirname "$prog")/../.libkeys.json" \
                    ${NC_TS_UNIT_KEYS:+--keys "$NC_TS_UNIT_KEYS"} 2>&1); then
                echo "$name: NOT RUN: it opens the built unit libraries and those in $LNK_DIR are not this checkout's: ${why:-the key check failed}" > "$log"
                echo "$name not run (the built units in $LNK_DIR do not match this checkout's unit keys)"
                exit 0
            fi
            # and the CPU column's library its run directory links for device='cpu' (audit w73a-cpu-beside: the same
            # guard as a linked check's, below)
            if ! why=$(host_beside_why "$column" "$(dirname "$prog")/../.libkeys-host.json"); then
                echo "$name: NOT RUN: it opens the CPU column's library beside its front for device='cpu', and the one in $LNK_DIR is not this checkout's: $why" > "$log"
                echo "$name not run (the CPU column's library in $LNK_DIR does not match this checkout's unit keys)"
                exit 0
            fi ;;
        *)
            # A LINKED CHECK (lane w50-tools, w48-finish doubt 2): it loads lib$LNK_NAME from $LNK_DIR at run time
            # (LD_LIBRARY_PATH above), so a stale library there would give it a verdict on units this checkout does not
            # hold. The same key check as a front program's (the build's list of linked checks names it); a library
            # with no key record or other keys leaves it NOT RUN with the reason, never a verdict.
            if [ -n "$LNK_LIB" ] && grep -q "^$name " "$out/logs/testsuite-linked-$column.txt" 2> /dev/null; then
                if ! candidate_lib && ! why=$($PY tools/ops/check_overlay.py libkeys --lib-dir "$LNK_DIR" --front "${LNK_LIB##*/}" \
                        --target "$(lib_target "$column")" --mode "$TS_MODE" --cache "$(dirname "$bin")/../.libkeys.json" \
                        ${NC_TS_UNIT_KEYS:+--keys "$NC_TS_UNIT_KEYS"} 2>&1); then
                    echo "$name: NOT RUN: it links lib$LNK_NAME and the library in $LNK_DIR is not this checkout's: ${why:-the key check failed}" > "$log"
                    echo "$name not run (the library in $LNK_DIR does not match this checkout's unit keys)"
                    exit 0
                fi
                # and the CPU column's library beside it, which its device='cpu' calls open (link_prepare THE CPU
                # COLUMN'S LIBRARY BESIDE A DEVICE LIBRARY): a stale one there would answer them from other sources
                if ! why=$(host_beside_why "$column" "$(dirname "$bin")/../.libkeys-host.json"); then
                    echo "$name: NOT RUN: lib$LNK_NAME opens the CPU column's library beside it for device='cpu', and the one in $LNK_DIR is not this checkout's: $why" > "$log"
                    echo "$name not run (the CPU column's library in $LNK_DIR does not match this checkout's unit keys)"
                    exit 0
                fi
            fi ;;
    esac
    if command -v readelf > /dev/null 2>&1; then
        rpath=$(readelf -d "$prog" 2> /dev/null | sed -n 's/.*(RPATH).*\[\(.*\)\]/\1/p')
        outside=$(tr ':' '\n' <<< "$rpath" | grep -v '^$' | grep -v -e "^$PWD/" -e '^\$ORIGIN' \
            | grep -v -x -F -e "$LNK_DIR" -e "$LNK_RT" | head -n 1)
        if [ -n "$outside" ]; then
            echo "$name: refused: $prog has a DT_RPATH outside this checkout ($outside); LD_LIBRARY_PATH cannot override it" > "$log"
            $PY tools/ops/native_checks_report.py result "$name" --log "$log" --rc 2 --seconds 0 --out-dir "$out/results"
            echo "$name rc=2 (refused: DT_RPATH)"
            exit 0
        fi
    fi
    # WHICH BUILT LIBRARIES THE CHECK OPENS (lane w976a, 2026-12-28; tools/ops/verdict_table.py CARRIED BY WHAT IT
    # OPENED): the units a program opens are chosen at run time (core/split_unit.mojo dlopen), so the loader says it, on
    # every column (lane w984; it was the CPU column on Linux alone). Linux, the GPU boxes included: glibc's
    # LD_DEBUG=files writes one file per process of the check, beside its log. macOS: dyld's DYLD_PRINT_LIBRARIES, every
    # process of the check into one file (DYLD_PRINT_TO_FILE), and only where dyld_names_opens has seen it name what a
    # program opens as it runs. A few lines per library opened, nothing per call. The trace is taken only when it holds
    # the check's own program; without one nothing is recorded and the row is decided by its key. By its absolute
    # path: a process of the check may have another working directory
    trace=() opened="" tracelog=$log.opened
    case "$tracelog" in /*) ;; *) tracelog=$PWD/$tracelog ;; esac
    rm -f "$tracelog".*
    if [ "$(uname -s)" = Linux ]; then
        trace=(env LD_DEBUG=files "LD_DEBUG_OUTPUT=$tracelog")
    elif [ "$(uname -s)" = Darwin ] && dyld_names_opens "$out"; then
        trace=(env DYLD_PRINT_LIBRARIES=1 "DYLD_PRINT_TO_FILE=$tracelog.0" "NC_TS_DYLD_TRACE=$tracelog.0")
    fi
    # under /usr/bin/time when the box has it: the check's peak RSS goes into its result (the GPU job's K and summary)
    if [ -x /usr/bin/time ] && /usr/bin/time -v true > /dev/null 2>&1; then
        /usr/bin/time -v -o "$log.time" timeout -k 30 "$limit" pixi run ${trace[@]+"${trace[@]}"} "$bin" > "$log" 2>&1
    else
        timeout -k 30 "$limit" pixi run ${trace[@]+"${trace[@]}"} "$bin" > "$log" 2>&1
    fi
    rc=$?
    if [ ${#trace[@]} -gt 0 ]; then
        opened=$(opened_libraries "$tracelog" "${prog##*/}" "${LNK_NAME#mojolearn_core}")
        rm -f "$tracelog".*
    fi
    rss=$(awk -F': *' '/Maximum resident set size/ {print $2}' "$log.time" 2> /dev/null); rm -f "$log.time"
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] && ! grep -qE '^Summary \[' "$log"; then
        # a crash before the summary: name the test that crashes alone
        echo "--- crash localisation (rc $rc, no TestSuite summary): each test alone with --only ---" >> "$log"
        pixi run "$bin" --skip-all 2> /dev/null | sed -n 's/^ *SKIP \[[^]]*\] *//p' > "$log.tests"
        # each test alone, every test at once up to the cores (independent processes)
        . "$(dirname "$0")/box_cores_lib.sh"; export TS_CORES=$(alloc_cores)
        export TS_RUN="$bin" TS_LOG="$log" TS_LIMIT="$limit"
        xargs -a "$log.tests" -P "${TS_CORES:-4}" -I{} bash -c '
            timeout -k 30 "$TS_LIMIT" pixi run "$TS_RUN" --only "$0" > "$TS_LOG.$0" 2>&1
            trc=$?
            if [ "$trc" -ne 0 ] && ! grep -qE "^Summary \[" "$TS_LOG.$0"; then
                echo "CRASHED $0 rc=$trc (alone, no summary)" > "$TS_LOG.$0.res"
            else
                { echo "alone $0 rc=$trc: $(grep -E "^ *(PASS|FAIL) \[" "$TS_LOG.$0" | head -n 1 | sed "s/^ *//")"
                  # (a failing one with its words: the skipped tests of --only were printed in their place, 2026-12-17)
                  [ "$trc" -eq 0 ] || grep -A 4 -E "^ *FAIL \[" "$TS_LOG.$0" | tail -n +2 | cut -c1-600; } > "$TS_LOG.$0.res"
            fi' {}
        while read -r t; do cat "$log.$t.res" >> "$log"; rm -f "$log.$t" "$log.$t.res"; done < "$log.tests"
        # a check whose main() runs plain functions (no TestSuite) lists no tests: nothing ran alone, so no order
        # dependence is shown (lane w70-portfolio, 2026-12-14: portfolio_check was reported as one)
        if [ ! -s "$log.tests" ]; then
            # the line carries the check's own exception: native_checks_report.py first_error reports the first
            # CRASHED line, so without it the summary named the runner, not the failure (lane w70a-nan)
            echo "CRASHED (rc $rc), no TestSuite tests to run alone (main() runs plain functions): $(grep -m 1 -E '^Unhandled exception' "$log" | cut -c1-300)" >> "$log"
        fi
        rm -f "$log.tests"
        grep -q '^CRASHED' "$log" || echo "CRASHED (rc $rc) with every test passing alone: an order dependence between tests" >> "$log"
    fi
    $PY tools/ops/native_checks_report.py result "$name" --log "$log" --rc "$rc" \
        --seconds "$(( $(date +%s) - start ))" ${rss:+--maxrss-kb "$rss"} ${opened:+--opened "$opened"} --out-dir "$out/results"
    echo "$name rc=$rc"
    exit 0 ;;
*)
    sed -n "2,/^# Parallel plan/p" "$0"; exit 2 ;;
esac
