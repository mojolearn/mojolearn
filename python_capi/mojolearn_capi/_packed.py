# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PACKED SETS AT THEIR FIRST USE: every GPU library set travels in its wheel inside one xz archive per vendor
(lib/libmojolearn_sets_<vendor>.tar.xz, written by tools/ops/capi_wheel.py pack; the archive's layout is
tools/ops/packed_sets.py), and the set of the library that is chosen is unpacked here, once, when that library is first
loaded. The CPU library is a plain file: a machine with no GPU never unpacks anything; `place_of` costs it one read of
columns.json, which names no archive for it.

WHAT IS UNPACKED. Only the chosen library's set (its front and its units), and the sets that set needs beside it
(columns.json "packs" -> "sets" -> "needs": a `fast` library opens its target's `identical` library from its own
directory, src/core/column_forward.mojo). The other sets of the archive stay packed: an install with libraries for
five NVIDIA architectures holds one set on disk, not five.

WHERE. The libraries find what they load BESIDE THEMSELVES: a front opens its units from the directory of its own image
(dladdr, src/core/split_unit.mojo), the CPU library and the same target's identical library from there too
(src/core/column_forward.mojo), and the Mojo runtime and libMojolearnMath through RUNPATH $ORIGIN / LC_RPATH
@loader_path. So a set is unpacked where everything else of lib/ is beside it:
  1. MOJOLEARN_UNPACK_DIR, when set: <it>/<archive directory> (below), the only place tried;
  2. else the package's own lib/, when it is writable: the members beside the other libraries, and the files written
     are added to the RECORD of the wheel that carries the archive, so `pip uninstall` removes them with it;
  3. else a per-user cache directory: $XDG_CACHE_HOME/mojolearn (Linux; ~/.cache/mojolearn without it) or
     ~/Library/Caches/mojolearn (macOS), in <archive directory>;
  4. else (no home directory, or one that cannot be written: a container run as an arbitrary user) a directory of this
     user alone under the system's temporary directory, <tmp>/mojolearn-<uid> (mode 0700; one that another user owns
     or can write is refused), in <archive directory>.
An <archive directory> is named <archive>-<first 20 hex of the archive's sha256>-<first 12 hex of the sha256 of the
lib/ path>: the archive's digest, so an upgrade never loads an older version's files, and the lib/ path, because the
directory holds the sets' members as files and a symbolic link to every other file of that lib/ (the libraries find
their neighbours there). `pip uninstall` leaves nothing in case 2, and in cases 1, 3 and 4 that one directory; an
unpack into such a directory removes the directories older versions of the same install left beside it.

HOW. The archive is checked whole against its sha256 and size in columns.json ("packs") before anything is written; then
each member wanted is written to a hidden part file of its own process, checked against its sha256 and size, and renamed
into place, so a half-written library is never visible under its name. One marker file per set, named by the archive's
digest and the set, is written last: only a set with its marker is loaded. Under a lock (an flock on a lock file beside
the place) one process unpacks and the others wait and find the markers; without a lock (a file system with none) they
do the same work harmlessly: every write is a rename of checked bytes. A process killed midway leaves part files, never
a marker: the next unpack (holding the lock) removes them and writes the set again. A second use costs reading
columns.json and one check per needed set that its marker exists. Refused in words naming the place and the remedy: no
room, no permission anywhere, a Python without the lzma module, an archive or a member that is not the bytes
columns.json names.

`mojolearn unpack` (python_capi/mojolearn_diagnostics.py) unpacks ahead of time (container images, read-only installs):
every set, or with --library the sets of the libraries named; with --check it re-reads every unpacked file against its
sha256.

PARALLEL PLAN: one archive is one xz stream (one LZMA2 dictionary spanning a vendor's sets: what makes it small), so it
is decompressed and written serially by nature; the hashing is done on the same pass, and reading stops at the last
member wanted. It runs once per install and set.

Standard library only and no relative import: the diagnostics command loads this file by its path without importing
the package (which would load a core library).
"""

import base64
import errno
import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
import tempfile

try:
    import lzma
except ImportError:  # a Python built without liblzma: refused in words when a packed set is chosen (_need_lzma)
    lzma = None
try:
    import fcntl
except ImportError:  # no flock: the unpackers do the same work harmlessly (module note, HOW)
    fcntl = None

#: the variable that names where packed sets are unpacked (module note, WHERE 1)
ENV_DIR = "MOJOLEARN_UNPACK_DIR"
#: an archive's suffix (tools/ops/packed_sets.py archive_name: libmojolearn_sets_<vendor>.tar.xz)
SUFFIX = ".tar.xz"
COLUMNS_FILE = "columns.json"
CHUNK = 1 << 20
#: the PyPI project that carries each vendor's archive (the reinstall a damaged archive's refusal names)
PROJECT_OF_VENDOR = {"cuda": "mojolearn-nvidia", "hip": "mojolearn-amd", "metal": "mojolearn"}
_NO_WRITE = (errno.EACCES, errno.EPERM, errno.EROFS)
#: a place that cannot even be MADE (audit w521a): no permission, or its path runs through something that is no
#: directory or does not resolve (a service user's HOME of /dev/null, a dangling link): the next place is tried, as for
#: one that cannot be written
_NO_PLACE = _NO_WRITE + (errno.ENOTDIR, errno.ENOENT, errno.ELOOP)


class PackedLibraryError(ImportError):
    """A packed library could not be unpacked: the text names the place and the remedy."""


class _NotWritable(Exception):
    """This place cannot be written (no permission, read-only, not this user's): the next place is tried."""


def place_of(libdir, name, environ=None):
    """The directory to open lib<name> from: `libdir` itself when lib<name> is not packed (no row of columns.json
    "packs" holds it, or its archive is not in `libdir`: the CPU library, a build directory, a native archive's plain
    libraries), else the directory its set is unpacked in, unpacked now when it is not yet (`ensure`). Called once per
    process, when the library is loaded."""
    found = _find(_rows(libdir, missing_ok=True), name)
    if found is None:
        return libdir
    archive, _row, set_name = found
    if not os.path.isfile(os.path.join(libdir, archive)):
        return libdir
    return ensure(libdir, archive, [set_name], environ)


def _rows(libdir, missing_ok=False):
    """The rows of `libdir`/columns.json "packs" ({archive: row}); {} when it has none (and, with `missing_ok`, when
    the directory has no columns.json at all: one made by hand)."""
    path = os.path.join(libdir, COLUMNS_FILE)
    try:
        with open(path) as fh:
            doc = json.load(fh)
    except FileNotFoundError:
        if missing_ok:
            return {}
        raise PackedLibraryError("mojolearn: %s is missing: reinstall the package (pip install --force-reinstall "
                                 "mojolearn)" % path) from None
    except (OSError, ValueError) as e:
        raise PackedLibraryError("mojolearn: %s cannot be read (%s): reinstall the package (pip install "
                                 "--force-reinstall mojolearn)" % (path, e)) from None
    packs = doc.get("packs") if isinstance(doc, dict) else None
    return {p.get("archive"): p for p in packs or [] if isinstance(p, dict)}


def pack_rows(libdir):
    """The rows of `libdir`/columns.json "packs" ({archive: row}); {} when it has none."""
    return _rows(libdir)


def _find(rows, name):
    """(archive, row, set) of the packed library lib<name>, None when no archive holds it."""
    stem = "lib" + name + "."
    for archive, row in sorted(rows.items()):
        for m in row.get("members") or []:
            if isinstance(m, dict) and str(m.get("file", "")).startswith(stem) and m.get("set"):
                return archive, row, m["set"]
    return None


def user_cache():
    """The per-user cache root: ~/Library/Caches/mojolearn (macOS), $XDG_CACHE_HOME/mojolearn or ~/.cache/mojolearn;
    None when this user has no home directory (`~` does not resolve to an absolute path) and no XDG_CACHE_HOME."""
    home = os.path.expanduser("~")
    home = home if os.path.isabs(home) else None
    if sys.platform == "darwin":
        return os.path.join(home, "Library", "Caches", "mojolearn") if home else None
    base = os.environ.get("XDG_CACHE_HOME")
    if not (base and os.path.isabs(base)):
        base = os.path.join(home, ".cache") if home else None
    return os.path.join(base, "mojolearn") if base else None


def temp_cache():
    """The last place (module note, WHERE 4): <the system's temporary directory>/mojolearn-<uid>."""
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return os.path.join(tempfile.gettempdir(), "mojolearn-%d" % uid)


def _private_dir(path):
    """`path` as a directory of this user alone (made 0700 when absent). _NotWritable when it cannot be made, is no
    directory, is another user's, or can be written by others: nothing is loaded from such a place."""
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except OSError:
        raise _NotWritable() from None
    try:
        st = os.lstat(path)
    except OSError:
        raise _NotWritable() from None
    mine = not hasattr(os, "getuid") or st.st_uid == os.getuid()
    if not stat.S_ISDIR(st.st_mode) or not mine or (st.st_mode & 0o022):
        raise _NotWritable()


def archive_directory(libdir, archive, row):
    """<archive>-<20 hex of its sha256>-<12 hex of the sha256 of lib/'s path> (module note, WHERE)."""
    return "%s-%s-%s" % (archive, row["sha256"][:20], _where(libdir))


def _where(libdir):
    return hashlib.sha256(os.path.abspath(libdir).encode("utf-8", "surrogateescape")).hexdigest()[:12]


def marker_name(archive, row, set_name):
    return ".%s-%s-%s.unpacked" % (archive, row["sha256"][:20], set_name)


def sets_with_needs(row, sets=None):
    """The sets to unpack for `sets` (None: every set of the archive): each with the sets it needs beside it
    (columns.json "packs" -> "sets" -> "needs"), in the row's order. A set the row does not hold is refused."""
    table = {s.get("set"): s for s in row.get("sets") or [] if isinstance(s, dict)}
    if sets is None:
        return list(table)
    todo, out = list(sets), []
    while todo:
        s = todo.pop()
        if s not in table:
            raise PackedLibraryError("mojolearn: %s holds no set %s (columns.json): the package is incomplete; "
                                     "reinstall it (pip install --force-reinstall mojolearn)" % (row.get("archive"), s))
        if s not in out:
            out.append(s)
            todo.extend(table[s].get("needs") or [])
    return [s for s in table if s in out]


def _complete(place, archive, row, wanted):
    return all(os.path.exists(os.path.join(place, marker_name(archive, row, s))) for s in wanted)


def ensure(libdir, archive, sets=None, environ=None, unpack_dir=None):
    """The directory the sets `sets` (None: every set) of `archive` (a file of `libdir`) are unpacked in, with the sets
    they need, unpacked now where they are not yet (module note, WHERE and HOW). `unpack_dir` (else
    MOJOLEARN_UNPACK_DIR) names the only place tried."""
    env = os.environ if environ is None else environ
    row = _rows(libdir).get(archive)
    if row is None or not row.get("sha256") or not isinstance(row.get("members"), list) \
            or not isinstance(row.get("sets"), list):
        raise PackedLibraryError("mojolearn: %s has no row for %s under packs: the package is incomplete; reinstall "
                                 "it (pip install --force-reinstall mojolearn)" % (os.path.join(libdir, COLUMNS_FILE),
                                                                                     archive))
    wanted = sets_with_needs(row, sets)
    directory = archive_directory(libdir, archive, row)
    given = unpack_dir or env.get(ENV_DIR)
    if given:
        place = os.path.join(os.path.abspath(os.path.expanduser(given)), directory)
        if _complete(place, archive, row, wanted):
            return place
        what = "%s=%s" % (ENV_DIR, given)
        try:
            return _unpack(libdir, archive, row, wanted, place, True, what)
        except _NotWritable:
            raise _refusal(OSError(errno.EACCES, "permission denied"), os.path.dirname(place), row, what) from None
    if _complete(libdir, archive, row, wanted):
        return libdir
    # the places beyond lib/: the per-user cache, then this user's directory under the temporary directory
    places = []
    cache = user_cache()
    if cache:
        places.append((os.path.join(cache, directory), "the per-user cache", False))
    places.append((os.path.join(temp_cache(), directory), "the temporary directory", True))
    for place, _what, _private in places:
        if _complete(place, archive, row, wanted):
            return place
    try:
        return _unpack(libdir, archive, row, wanted, libdir, False, "the package's lib directory")
    except _NotWritable:
        pass
    for place, what, private in places:
        try:
            return _unpack(libdir, archive, row, wanted, place, True, what, private)
        except _NotWritable:
            continue
    raise PackedLibraryError(
        "mojolearn: %s cannot be unpacked: no permission to write the package's lib directory (%s), %s. Set %s to a "
        "directory you can write, or run `mojolearn unpack` once as a user who can write the package's lib directory"
        % (archive, libdir, " nor ".join("%s (%s)" % (w, os.path.dirname(p)) for p, w, _x in places), ENV_DIR))


# ---- one unpack


def _lock(path):
    """An open, flock-held lock file at `path` (the fd), None when there is no lock to hold (a file system without one,
    a platform without flock). Raises _NotWritable when the directory cannot be written (no permission, read-only); any
    other failure is the caller's OSError."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as e:
        if e.errno in _NO_WRITE:
            raise _NotWritable() from None
        raise
    if fcntl is None:
        # (audit w521a: the fd was returned as if held, so the sweep of part files and the removal of older
        # directories, which are safe only under the lock, ran with no lock at all)
        os.close(fd)
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError:
        os.close(fd)
        return None
    return fd


def _unpack(libdir, archive, row, wanted, place, mirror, what, private=False):
    """The sets `wanted` of `archive` into `place`, under the lock of that place. `mirror` False: `place` is the
    package's lib/ (WHERE 2: the members beside the other libraries, the files written added to the RECORD of the wheel
    that carries the archive). `mirror` True: `place` is an <archive directory> (WHERE 1, 3, 4), which also gets a
    symbolic link to every other file of lib/; `private`: its parent must be this user's alone (WHERE 4). Sets whose
    marker is already there are left as they are. _NotWritable when the place cannot be written."""
    try:
        if mirror:
            root = os.path.dirname(place)
            if private:
                _private_dir(root)
            try:
                os.makedirs(place, exist_ok=True)
            except OSError as e:
                if e.errno in _NO_PLACE:
                    # (audit w521a: a HOME of /dev/null gave ENOTDIR here and refused the import, the temporary
                    # directory never tried)
                    raise _NotWritable() from None
                raise
            lock = os.path.join(root, "." + os.path.basename(place) + ".lock")
        else:
            lock = os.path.join(libdir, "." + archive + ".lock")
        fd = _lock(lock)
    except _NotWritable:
        raise
    except OSError as e:
        if e.errno in _NO_WRITE:
            raise _NotWritable() from None
        raise _refusal(e, place, row, what) from None
    try:
        missing = [s for s in wanted if not os.path.exists(os.path.join(place, marker_name(archive, row, s)))]
        if not missing:
            return place   # another process unpacked them while this one waited
        if not mirror:
            # the lock file in the RECORD at once: an unpack refused below (no room, no lzma) leaves nothing pip keeps
            _record(libdir, archive, [], [os.path.basename(lock)])
        try:
            if fd is not None:
                _sweep_parts(place)
                if mirror:
                    _prune_older(os.path.dirname(place), os.path.basename(place), archive, _where(libdir))
            _room(place, row, missing)
            written = _extract(os.path.join(libdir, archive), row, place, missing)
            if mirror:
                _link_neighbours(libdir, place, row)
            markers = [marker_name(archive, row, s) for s in missing]
            for marker in markers:
                _write_marker(os.path.join(place, marker), archive, row)
        except OSError as e:
            if e.errno in _NO_WRITE:
                raise _NotWritable() from None
            raise _refusal(e, place, row, what) from None
        if not mirror:
            _record(libdir, archive, [m for m in row["members"] if m["file"] in written], markers)
        return place
    finally:
        if fd is not None:
            os.close(fd)


def _link_neighbours(libdir, place, row):
    """A symbolic link in `place` to every other file of lib/ (not the hidden files, the archives, or any member of
    this archive: the members wanted are files of `place`), so the libraries find their neighbours there."""
    members = {m["file"] for m in row["members"]}
    src = os.path.abspath(libdir)
    for entry in sorted(os.listdir(src)):
        if entry.startswith(".") or entry.endswith(SUFFIX) or entry in members:
            continue
        try:
            os.symlink(os.path.join(src, entry), os.path.join(place, entry))
        except FileExistsError:
            pass


def _prune_older(root, current, archive, where):
    """The <archive directory> an older version of the same install (the same lib/ path, another digest of the same
    archive) left in `root`, and its lock file, removed (called holding the lock of the current one)."""
    try:
        entries = os.listdir(root)
    except OSError:
        return
    for entry in entries:
        if entry != current and entry.startswith(archive + "-") and entry.endswith("-" + where) \
                and os.path.isdir(os.path.join(root, entry)) and not os.path.islink(os.path.join(root, entry)):
            shutil.rmtree(os.path.join(root, entry), ignore_errors=True)
            try:
                os.unlink(os.path.join(root, "." + entry + ".lock"))
            except OSError:
                pass


# ---- the steps


def _need_lzma(archive):
    if lzma is None:
        raise PackedLibraryError(
            "mojolearn: this Python has no lzma module (it was built without liblzma), so %s cannot be unpacked. Use a "
            "Python that has it (the python.org, conda, Homebrew and Linux distribution builds do; a Python built from "
            "source needs the liblzma headers, e.g. liblzma-dev or xz-devel, when it is built), or unpack the libraries "
            "once with such a Python (`mojolearn unpack`, then this Python finds them), or use the CPU library "
            "(MOJOLEARN_VENDOR=cpu)" % archive)


def _room(where, row, sets):
    need = sum(int(m.get("size", 0)) for m in row["members"] if m.get("set") in sets)
    try:
        free = shutil.disk_usage(where).free
    except OSError:
        return
    if free < need + (16 << 20):
        raise PackedLibraryError(
            "mojolearn: no room to unpack %s of %s at %s: it needs %d MB, %d MB are free. Free space there, or set %s "
            "to a directory with room (or run `mojolearn unpack --dir DIR` and set %s=DIR)"
            % (", ".join(sets), row["archive"], where, need >> 20, free >> 20, ENV_DIR, ENV_DIR))


def _refusal(error, place, row, what="the package's lib directory"):
    """A PackedLibraryError naming the place and the remedy for an OSError while unpacking."""
    archive = row.get("archive", "the packed libraries")
    if getattr(error, "errno", None) in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
        return PackedLibraryError(
            "mojolearn: no room to unpack %s at %s (%s): free space there, or set %s to a directory with room"
            % (archive, place, what, ENV_DIR))
    if getattr(error, "errno", None) in _NO_WRITE:
        return PackedLibraryError(
            "mojolearn: %s cannot be unpacked at %s (%s): no permission to write there. Set %s to a directory you can "
            "write, or run `mojolearn unpack` once as a user who can write the package's lib directory"
            % (archive, place, what, ENV_DIR))
    return PackedLibraryError("mojolearn: %s could not be unpacked at %s (%s): %s" % (archive, place, what, error))


def _damaged(archive, row, why):
    project = PROJECT_OF_VENDOR.get(row.get("vendor"), "mojolearn")
    return PackedLibraryError(
        "mojolearn: %s is not the archive this package was released with (%s). Reinstall the package that carries it "
        "(pip install --force-reinstall --no-deps %s)" % (archive, why, project))


def _extract(archive_path, row, dest, sets):
    """The members of the sets `sets` into `dest`, each checked against its sha256 and size in `row` and renamed into
    place from a part file of this process; the archive itself is checked whole first, and reading stops at the last
    member wanted. Returns the names of the members written."""
    name = os.path.basename(archive_path)
    _need_lzma(name)
    h, size = hashlib.sha256(), 0
    try:
        with open(archive_path, "rb") as fh:
            for block in iter(lambda: fh.read(CHUNK), b""):
                h.update(block)
                size += len(block)
    except OSError as e:
        raise _damaged(name, row, "it cannot be read: %s" % e) from None
    if size != row.get("size") or h.hexdigest() != row.get("sha256"):
        raise _damaged(name, row, "%d bytes of sha256 %s, columns.json names %s bytes of sha256 %s"
                       % (size, h.hexdigest()[:16], row.get("size"), str(row.get("sha256"))[:16]))
    listed = {m["file"]: m for m in row["members"]}
    want = {f: m for f, m in listed.items() if m.get("set") in sets}
    seen, written = set(), []
    try:
        with lzma.open(archive_path, "rb") as xz, tarfile.open(fileobj=xz, mode="r|") as tar:
            for info in tar:
                member = info.name
                if member not in listed or member in seen or not info.isreg():
                    raise _damaged(name, row, "it holds %r, which columns.json does not list" % member)
                seen.add(member)
                if member not in want:
                    continue   # (a library of a set that stays packed: the stream is read past it)
                part = os.path.join(dest, ".%s.part-%d" % (member, os.getpid()))
                try:
                    src = tar.extractfile(info)
                    mh, n = hashlib.sha256(), 0
                    with open(part, "wb") as out:
                        for block in iter(lambda: src.read(CHUNK), b""):
                            mh.update(block)
                            out.write(block)
                            n += len(block)
                        out.flush()
                        os.fsync(out.fileno())
                    if n != want[member]["size"] or mh.hexdigest() != want[member]["sha256"]:
                        raise _damaged(name, row, "its member %s is not the bytes columns.json names" % member)
                    os.chmod(part, 0o755)
                    os.replace(part, os.path.join(dest, member))
                finally:
                    if os.path.lexists(part):
                        os.unlink(part)
                written.append(member)
                if len(written) == len(want):
                    break   # (the whole archive was hashed above: what follows is other sets' libraries)
    except (lzma.LZMAError, EOFError, tarfile.TarError) as e:
        raise _damaged(name, row, "it does not decompress: %s" % e) from None
    # (an OSError of a write goes to the caller, which names its place: a place that cannot be written gives way to the
    # next one, every other failure is refused in words, _refusal)
    missing = sorted(set(want) - set(written))
    if missing:
        raise _damaged(name, row, "it lacks %s" % ", ".join(missing[:4]))
    return set(written)


def _write_marker(path, archive, row):
    part = "%s.part-%d" % (path, os.getpid())
    with open(part, "w") as fh:
        json.dump({"archive": archive, "sha256": row["sha256"]}, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, path)


def _sweep_parts(directory):
    """The part files a killed unpack left (called holding the lock: no other unpacker is writing)."""
    for entry in os.listdir(directory):
        if entry.startswith(".") and ".part-" in entry:
            try:
                os.unlink(os.path.join(directory, entry))
            except OSError:
                pass


def _record_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return "sha256=" + base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode()


def _record(libdir, archive, members, extra):
    """Add the files written in lib/ (`members`: the rows of the members written, with their checked hashes; `extra`:
    the lock and the markers) to the RECORD of the installed wheel that lists `archive`, so `pip uninstall` removes
    them. Nothing when no RECORD lists it (a directory that is no installed wheel) or it cannot be written. Called
    holding the lock: one writer at a time."""
    lib = os.path.abspath(libdir)
    pkg = os.path.dirname(lib)
    site = os.path.dirname(pkg)
    rel = os.path.basename(pkg) + "/" + os.path.basename(lib) + "/"
    try:
        entries = sorted(os.listdir(site))
    except OSError:
        return False
    for entry in entries:
        if not entry.endswith(".dist-info"):
            continue
        record = os.path.join(site, entry, "RECORD")
        try:
            with open(record) as fh:
                text = fh.read()
        except OSError:
            continue
        lines = text.splitlines()
        if not any(line.startswith(rel + archive + ",") for line in lines):
            continue
        have = {line.rsplit(",", 2)[0] for line in lines if line.strip()}
        add = []
        for m in members:
            if rel + m["file"] not in have:
                digest = base64.urlsafe_b64encode(bytes.fromhex(m["sha256"])).rstrip(b"=").decode()
                add.append("%s%s,sha256=%s,%d" % (rel, m["file"], digest, m["size"]))
        for name in extra:
            if rel + name not in have:
                add.append("%s%s,," % (rel, name))
        if add:
            try:
                with open(record, "a") as fh:
                    fh.write(("" if text.endswith("\n") or not text else "\n") + "\n".join(add) + "\n")
            except OSError:
                return False
        return True
    return False


# ---- ahead of time (mojolearn unpack)


def unpack_all(libdir, unpack_dir=None, check=False, libraries=None):
    """Every packed set of `libdir` unpacked (`ensure`; `unpack_dir` as MOJOLEARN_UNPACK_DIR), or with `libraries` (core
    library names: mojolearn_core_sm_80_identical, ...) the sets of those libraries and what they need; and with `check`
    every unpacked member re-read against its sha256. Returns [(archive, place, sets, problems)]. A library named that
    no installed archive holds is refused."""
    rows = _rows(libdir)
    wanted = {}   # archive -> None (every set) or the list of sets
    if libraries:
        for name in libraries:
            found = _find(rows, name)
            if found is None or not os.path.isfile(os.path.join(libdir, found[0])):
                raise PackedLibraryError("mojolearn: %s is no packed library installed in %s (packed: %s)" % (
                    name, libdir, ", ".join(sorted(m["file"].split(".", 1)[0][3:] for a, r in rows.items()
                                                   if os.path.isfile(os.path.join(libdir, a))
                                                   for m in r.get("members") or []
                                                   if m.get("file", "").startswith("libmojolearn_core_"))) or "none"))
            wanted.setdefault(found[0], []).append(found[2])
    else:
        wanted = {a: None for a in rows if os.path.isfile(os.path.join(libdir, a))}   # (not a vendor not installed)
    out = []
    for archive in sorted(wanted):
        row = rows[archive]
        place = ensure(libdir, archive, wanted[archive], unpack_dir=unpack_dir)
        sets = sets_with_needs(row, wanted[archive])
        problems = []
        if check:
            for m in row["members"]:
                if m.get("set") not in sets:
                    continue
                path = os.path.join(place, m["file"])
                if not os.path.isfile(path):
                    problems.append("%s is missing" % path)
                elif _record_hash(path) != "sha256=" + base64.urlsafe_b64encode(
                        bytes.fromhex(m["sha256"])).rstrip(b"=").decode():
                    problems.append("%s is not the bytes columns.json names" % path)
        out.append((archive, place, sets, problems))
    return out
