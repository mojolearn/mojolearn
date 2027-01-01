# Wheel size studies, run by hand

Every build that packs wheels writes `wheel_sizes.tsv` and `wheel_sizes.txt` (`tools/ops/wheel_sizes.py`). The three
studies below answer "what would make a wheel smaller". No build, workflow or release step runs them.

**When.** Once on the first green wheel build, and again when the table's change column jumps.

**Who and where.** The orchestrator, on the Linux CPU box while it is up (GNU `strip` reads the Linux libraries; the Mac's
does not), from the checkout's root. They read a build's results and write only into a directory of their own. They change
no wheel, and nothing they make is shipped. Verify and everything it needs stay in the wheel whatever a study finds
(AGENTS.md, "The verify command is protected").

```sh
R=<the build job's results directory>        # holds libs/ (as built) and dist/ (the wheels)
W=$HOME/mojolearn-evidence/wheel-sizes-adhoc/<commit12>; mkdir -p "$W"
export PYTHONPATH=tools/ops
```

## 1. Stripping

The wheels already ship stripped libraries: `relocate` in `tools/ops/capi_wheel.py` runs `strip --strip-unneeded` on Linux
and `strip -x`, then `codesign`, on macOS. So the libraries in `libs/` are the unstripped side, and the question is what
stripping saves and whether a stronger flag saves more.

**The symbols that must survive**, because something looks them up by name at run time:

| symbol | in | looked up by |
|---|---|---|
| `mjunit_<unit>_v1` | each unit | the front, `dlsym` at the unit's first use (`src/core/split_unit.mojo`, `_split_unit_open`) |
| every `mojolearn_*` function of `src/capi/mojolearn_core.h` | each front | every language's package, and programs linked with the library |
| `mojolearn_select_library`, `mojolearn_select_note` | `libmojolearn_select` | the Python package (`_runtime.py`, `_choose`) |
| the math functions | `libMojolearnMath` | the dynamic loader, for our libraries and the bundled runtime |
| each runtime library's exports | the bundled runtime | the dynamic loader |

The front also asks `dladdr` which file it was loaded from. It reads the file's name only, so no local symbol is needed.

**Linux.** All of these are in the dynamic symbol table (`.dynsym`, `.dynstr`), which is loaded with the library.

| flags | the symbols above | use |
|---|---|---|
| `--strip-debug` | kept (local symbols too) | compare |
| `--strip-unneeded` | kept | what ships |
| `--strip-all` | kept: on a shared library it removes `.symtab` and the debug sections, not `.dynsym` | compare |
| `--strip-section-headers` | still loadable, but the wheel audit finds the dynamic section through the section headers (`elf_dynamic`) and the export check uses `nm -D` | do not use |
| `-K`, `-N`, `-R .dynsym` and other edits of named symbols or sections | can remove a name above | do not use |

Strip before `patchelf`, never after it (the order in `relocate`).

**macOS.** `strip -x` removes local symbols and keeps every global one; `strip -S` removes debug symbols only. Both keep the
names above. Do not use `strip` with no flag, or `-s` / `-R` lists, on a library. Sign again after any strip
(`codesign --force --sign -`): arm64 refuses a file whose signature does not match.

**Commands** (Linux; each library is one unit, one process per core):

```sh
J=$(nproc)
for v in asbuilt debug unneeded all; do mkdir -p "$W/$v/lib" && cp "$R"/libs/*.so "$R/libs/units.json" "$W/$v/lib/"; done
for v in debug unneeded all; do find "$W/$v/lib" -name '*.so' -print0 | xargs -0 -n 1 -P "$J" strip "--strip-$v"; done

# each variant zipped as the packer does (deflate, level 9), side by side
cat > "$W/zip_variant.py" <<'PY'
import sys, zipfile
from pathlib import Path
variant = Path(sys.argv[1])
with zipfile.ZipFile(variant / "mojolearn_core-0-py3-none-linux_x86_64.whl", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted((variant / "lib").glob("*.so")):
        z.writestr("mojolearn/lib/" + p.name, p.read_bytes(), zipfile.ZIP_DEFLATED, 9)
PY
printf '%s\n' asbuilt debug unneeded all | xargs -P 4 -I {} python3 "$W/zip_variant.py" "$W/{}"

# the plain libraries: each variant against the one that ships
python3 tools/ops/wheel_sizes.py "$W"/unneeded/*.whl --out "$W/unneeded"
for v in asbuilt debug all; do python3 tools/ops/wheel_sizes.py "$W/$v"/*.whl --out "$W/$v" --previous "$W/unneeded"; done

# the GPU libraries travel in one xz archive per vendor: the archive's size, not the zip's, is what counts for them
for v in asbuilt unneeded all; do python3 tools/ops/packed_sets.py measure "$W/$v"/*.whl | tee "$W/$v/packed.txt"; done
```

`packed_sets.py measure` needs about 3 GB for each compression it runs at once and picks its own number of workers, so the
last loop runs one variant at a time.

**Check that a variant still works** before proposing it. The exports, then the real load of every unit:

```sh
cat > "$W/exports.py" <<'PY'
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import capi_split as C, release_targets as RT
lib, jobs = Path(sys.argv[1]), []
for target, mode in [("host", "identical")] + list(RT.release_libraries("linux")):
    suffix = C.library_suffix(target, mode)
    for p in lib.glob("libmojolearn_*" + suffix):
        unit = p.name[:-len(suffix)].removeprefix("libmojolearn_unit_")
        if p.name == "libmojolearn_core" + suffix or unit.isalnum():
            jobs.append((p, target, mode))
with ThreadPoolExecutor() as pool:
    bad = [line for found in pool.map(lambda j: C.export_problems(*j), jobs) for line in found]
print("\n".join(bad) or "exports: every one of %d libraries passes" % len(jobs))
sys.exit(bool(bad))
PY
python3 "$W/exports.py" "$W/all/lib"
python3 -I tools/ops/wheel_units_load.py "$W/all/lib" --front mojolearn_core
```

The load check uses the build tree's runtime libraries through the libraries' own run path, so run it on the box that built
them, before its worktree goes.

**Record:** per variant, the CPU libraries' compressed and uncompressed bytes, each vendor archive's bytes, and the two
checks' results.

**The price of changing the flag.** `capi_wheel.py` is an input of every library's build key and verify key
(`KEY_BUILD` in `tools/ops/capi_split.py`). Changing the flag there rebuilds and verifies everything again, so it goes in with
a wave that does so anyway, and only for a saving worth that.

## 2. Compression of the wheel's zip

Members are deflated at level 9, the highest. A wheel's zip is limited in practice to stored and deflated members, because
installers and the package index have to read it; check their current rules before proposing another method. What can
still be learned is how much level 9 saves over 6, and what one xz stream over the CPU libraries would save (study 3).

```sh
cat > "$W/levels.py" <<'PY'
import sys, time, zipfile, zlib
from concurrent.futures import ProcessPoolExecutor
import packed_sets as PS, wheel_sizes as S

def one(job):
    path, member = job
    with zipfile.ZipFile(path) as z:
        data = z.read(member)
    return S.class_of(member), len(data), len(zlib.compress(data, 6)), len(zlib.compress(data, 9))

if __name__ == "__main__":
    path = sys.argv[1]
    with zipfile.ZipFile(path) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        cpu = {n.rsplit("/", 1)[-1]: z.read(n) for n in names
               if n.startswith("mojolearn/lib/libmojolearn_") and n.endswith(".so")}
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(one, [(path, n) for n in names]))
    for cls in sorted({r[0] for r in rows}):
        print(cls, *("%s=%d" % (w, sum(r[i] for r in rows if r[0] == cls))
                     for i, w in ((1, "plain"), (2, "level6"), (3, "level9"))))
    archive = PS.write_archive(cpu)
    began = time.monotonic()
    PS.read_archive(archive)
    print("cpu libraries: plain=%d deflate9=%d one_xz=%d unpack_s=%.1f" % (
        sum(map(len, cpu.values())), sum(len(zlib.compress(d, 9)) for d in cpu.values()), len(archive),
        time.monotonic() - began))
PY
python3 "$W/levels.py" "$R"/dist/mojolearn_core-*.whl | tee "$W/levels.txt"
```

The xz stream is serial by nature (one dictionary over all the libraries is what makes it small); the rest uses every core.

**Record:** the lines of `levels.txt`, and the machine.

## 3. Compressing the CPU libraries

The GPU libraries already travel compressed and are unpacked at their first use (`tools/ops/packed_sets.py`,
`python_capi/mojolearn_capi/_packed.py`). The CPU libraries are plain files on purpose. Before changing that:

**Where the unpacking would have to be.** The loader maps a library from a file, so a compressed one must be written out
first. Two places open them:

- `_load` in `python_capi/mojolearn_capi/_runtime.py` opens the CPU front with `ctypes.CDLL`. `_packed.place_of`, called
  just before it, is where the GPU sets are unpacked, and is where the CPU set would be.
- `_split_unit_open` in `src/core/split_unit.mojo` opens each unit, at its first use, from the directory the front itself
  was loaded from. The core does not decompress, so front and units must be unpacked together, before the front is opened.
  Unpacking one unit at a time would need a decompressor in the core and a place to write from there.

A GPU library opens the CPU library beside itself, so a GPU install would need the CPU set unpacked too.

**What it costs.**

- Import: today `import mojolearn` on a CPU machine unpacks nothing. It would pay `unpack_s` of study 2, the sha256 of the
  archive and of each file, and the writes, once per install; later imports check that the marker file is there.
- Disk: the archive and the unpacked libraries are both kept.
- What can fail: a Python without `lzma`, a read-only install with no writable cache, or no room would make the import
  itself fail. Today those stop only a user who chose a GPU library. Containers would run `mojolearn unpack` when built.
- The library choice (`adapters/select/mojolearn_select.c`) accepts a packed library only when `columns.json` names its
  archive, so the CPU row would need that too.
- The other languages are not affected if their archives keep carrying plain files, as they do for the GPU sets.

**What it does to the verify smoke.** `tools/ops/wheel_verify_smoke.sh` installs into a new environment each time, so every
run would pay the first unpack. Its `core-verify` and `units-load` steps read `mojolearn/lib/` directly. `core-verify` unpacks
first only for a GPU target, so the CPU run would need `unpack_installed --library mojolearn_core` as well. The release
build's CPU column reads the wheel through `tools/release_core_columns.py unpack`, which already opens archives.

**Measure** before deciding. The first two lines are today's cost, the GPU line what an unpack costs in the same install:

```sh
python3 -m venv "$W/venv" && "$W/venv/bin/pip" install -q --no-index --find-links "$R/dist" mojolearn
cd "$W"; unset PYTHONPATH
for i in 1 2; do /usr/bin/time -f "import %e s, %M kB" "$W/venv/bin/python" -c 'import mojolearn'; done
/usr/bin/time -f "unpack of every GPU set %e s, %M kB" "$W/venv/bin/python" -I -m mojolearn_diagnostics unpack
```

**Record:** the saving (`deflate9` less `one_xz`), `unpack_s`, and the import times. Propose it only when the core wheel is
near its size limit and studies 1 and 2 do not bring it back: the saving is in the download, and the cost is in every
user's first import.
