# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PACKED SETS AT THEIR FIRST USE: a `fast` library set that travels in its wheel as one xz archive
(lib/libmojolearn_core_<target>_<mode>.tar.xz, written by tools/ops/capi_wheel.py pack; the list of packed sets and the
archive's layout are tools/ops/packed_sets.py) is unpacked here when, and only when, its library is the one chosen.
`identical` and CPU users never reach any of it: `place_of` costs them one check that no archive lies beside the
chosen library.

WHERE. The libraries find what they load BESIDE THEMSELVES: a front opens its units from the directory of its own image
(dladdr, src/core/split_unit.mojo), the CPU library and the same target's identical library from there too
(src/core/column_forward.mojo), and the Mojo runtime and libMojolearnMath through RUNPATH $ORIGIN / LC_RPATH
@loader_path. So a set is unpacked where everything else of lib/ is beside it:
  1. MOJOLEARN_FAST_DIR, when set: <it>/<set directory> (below), the only place tried;
  2. else the package's own lib/, when it is writable: the members beside the other libraries, and the files written
     are added to the RECORD of the wheel that carries the archive, so `pip uninstall` removes them with it;
  3. else a per-user cache directory: $XDG_CACHE_HOME/mojolearn (Linux; ~/.cache/mojolearn without it) or
     ~/Library/Caches/mojolearn (macOS), in <set directory>.
A <set directory> is named <archive>-<first 20 hex of the archive's sha256>-<first 12 hex of the sha256 of the lib/
path>: the archive's digest, so an upgrade never loads an older version's files, and the lib/ path, because the
directory holds the set's members as files and a symbolic link to every other file of that lib/ (the libraries find
their neighbours there). `pip uninstall` leaves nothing in case 2, and in cases 1 and 3 that one directory.

HOW. The archive is checked whole against its sha256 and size in columns.json ("packs") before anything is written; then
each member is written to a hidden part file of its own process, checked against its sha256 and size, and renamed into
place, so a half-written library is never visible under its name. A marker file named by the archive's digest is
written last: only a set with its marker is loaded. Under a lock (an flock on a lock file beside the place) one process
unpacks and the others wait and find the marker; without a lock (a file system with none) they do the same work
harmlessly: every write is a rename of checked bytes. A process killed midway leaves part files or a temporary
directory, never a marker: the next unpack (holding the lock) removes them and starts again. A second use costs reading
columns.json and one check that the marker exists. Refused in words naming the place and the remedy: no room, no
permission, a Python without the lzma module, an archive or a member that is not the bytes columns.json names.

`mojolearn unpack-fast` (python_capi/mojolearn_diagnostics.py) unpacks every packed set ahead of time (container images,
read-only installs) and with --check re-reads every unpacked file against its sha256.

PARALLEL PLAN: one archive is one xz stream (one LZMA2 dictionary spanning the set: what makes it small), so it is
decompressed and written serially by nature; the hashing is done on the same pass. It runs once per install.

Standard library only and no relative import: the diagnostics command loads this file by its path without importing
the package (which would load a core library).
"""

import base64
import errno
import hashlib
import json
import os
import shutil
import sys
import tarfile

try:
    import lzma
except ImportError:  # a Python built without liblzma: refused in words when a packed set is chosen (_need_lzma)
    lzma = None
try:
    import fcntl
except ImportError:  # no flock: the unpackers do the same work harmlessly (module note, HOW)
    fcntl = None

#: the variable that names where packed sets are unpacked (module note, WHERE 1)
ENV_DIR = "MOJOLEARN_FAST_DIR"
#: the archive of the library lib<name>: lib<name>.tar.xz (tools/ops/packed_sets.py archive_name)
SUFFIX = ".tar.xz"
COLUMNS_FILE = "columns.json"
CHUNK = 1 << 20


class PackedLibraryError(ImportError):
    """A packed library could not be unpacked: the text names the place and the remedy."""


class _NotWritable(Exception):
    """The package's lib/ cannot be written: the per-user cache is tried."""


def archive_path(libdir, name):
    """The archive that would hold the library lib<name> (it exists only for a packed set's front)."""
    return os.path.join(libdir, "lib" + name + SUFFIX)


def place_of(libdir, name, environ=None):
    """The directory to open lib<name> from: `libdir` itself when lib<name> is not packed (one check: no archive beside
    it), else the directory its set is unpacked in, unpacked now when it is not yet (`ensure`)."""
    archive = archive_path(libdir, name)
    if not os.path.isfile(archive):
        return libdir
    return ensure(libdir, os.path.basename(archive), environ)


def pack_rows(libdir):
    """The rows of `libdir`/columns.json "packs" ({archive: row}); {} when it has none."""
    try:
        with open(os.path.join(libdir, COLUMNS_FILE)) as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as e:
        raise PackedLibraryError("mojolearn: %s cannot be read (%s): reinstall the package (pip install "
                                 "--force-reinstall mojolearn)" % (os.path.join(libdir, COLUMNS_FILE), e)) from None
    return {p.get("archive"): p for p in doc.get("packs") or [] if isinstance(p, dict)}


def user_cache():
    """The per-user cache root: ~/Library/Caches/mojolearn (macOS), $XDG_CACHE_HOME/mojolearn or ~/.cache/mojolearn."""
    if sys.platform == "darwin":
        return os.path.join(os.path.expanduser("~"), "Library", "Caches", "mojolearn")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "mojolearn")


def set_directory(libdir, archive, row):
    """<archive>-<20 hex of its sha256>-<12 hex of the sha256 of lib/'s path> (module note, WHERE)."""
    where = hashlib.sha256(os.path.abspath(libdir).encode("utf-8", "surrogateescape")).hexdigest()[:12]
    return "%s-%s-%s" % (archive, row["sha256"][:20], where)


def marker_name(archive, row):
    return ".%s-%s.unpacked" % (archive, row["sha256"][:20])


def ensure(libdir, archive, environ=None, fast_dir=None):
    """The directory the set of `archive` (a file of `libdir`) is unpacked in, unpacked now when it is not yet (module
    note, WHERE and HOW). `fast_dir` (else MOJOLEARN_FAST_DIR) names the only place tried."""
    env = os.environ if environ is None else environ
    rows = pack_rows(libdir)
    row = rows.get(archive)
    if row is None or not row.get("sha256") or not isinstance(row.get("members"), list):
        raise PackedLibraryError("mojolearn: %s has no row for %s under packs: the package is incomplete; reinstall "
                                 "it (pip install --force-reinstall mojolearn)" % (os.path.join(libdir, COLUMNS_FILE),
                                                                                     archive))
    marker = marker_name(archive, row)
    given = fast_dir or env.get(ENV_DIR)
    if given:
        place = os.path.join(os.path.abspath(os.path.expanduser(given)), set_directory(libdir, archive, row))
        if os.path.exists(os.path.join(place, marker)):
            return place
        return _unpack_mirror(libdir, archive, row, place, "%s=%s" % (ENV_DIR, given))
    if os.path.exists(os.path.join(libdir, marker)):
        return libdir
    cached = os.path.join(user_cache(), set_directory(libdir, archive, row))
    if os.path.exists(os.path.join(cached, marker)):
        return cached
    try:
        return _unpack_beside(libdir, archive, row)
    except _NotWritable:
        return _unpack_mirror(libdir, archive, row, cached, "the per-user cache")


# ---- the two places


def _lock(path, place, row):
    """An open, flock-held lock file at `path` (the fd), None when the file system has no lock. Raises _NotWritable
    when the directory cannot be written (no permission, read-only)."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as e:
        if e.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise _NotWritable() from None
        raise _refusal(e, place, row) from None
    if fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            os.close(fd)
            return None
    return fd


def _unpack_beside(libdir, archive, row):
    """The set's members into the package's lib/ beside the other libraries (WHERE 2), under the lock
    .<archive>.lock; the files written are added to the RECORD of the wheel that carries the archive."""
    lock = os.path.join(libdir, "." + archive + ".lock")
    fd = _lock(lock, libdir, row)
    try:
        marker = os.path.join(libdir, marker_name(archive, row))
        if os.path.exists(marker):
            return libdir   # another process unpacked it while this one waited
        # the lock file in the RECORD at once: an unpack refused below (no room, no lzma) leaves nothing pip keeps
        _record(libdir, archive, [], [os.path.basename(lock)])
        if fd is not None:
            _sweep_parts(libdir)
        try:
            _room(libdir, row)
            _extract(os.path.join(libdir, archive), row, libdir)
            _write_marker(marker, archive, row)
        except OSError as e:
            if e.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
                raise _NotWritable() from None
            raise _refusal(e, libdir, row) from None
        _record(libdir, archive, row["members"], [os.path.basename(marker)])
        return libdir
    finally:
        if fd is not None:
            os.close(fd)


def _unpack_mirror(libdir, archive, row, place, what):
    """The set's members into `place` (WHERE 1 and 3) with a symbolic link to every other file of lib/, built in a
    temporary directory beside it and renamed into place whole, under the lock .<set directory>.lock."""
    root = os.path.dirname(place)
    try:
        os.makedirs(root, exist_ok=True)
    except OSError as e:
        raise _refusal(e, root, row, what) from None
    try:
        fd = _lock(os.path.join(root, "." + os.path.basename(place) + ".lock"), root, row)
    except _NotWritable:
        raise _refusal(OSError(errno.EACCES, "permission denied"), root, row, what) from None
    marker = marker_name(archive, row)
    try:
        if os.path.exists(os.path.join(place, marker)):
            return place
        tmp = "%s.tmp-%d" % (place, os.getpid())
        if fd is not None:
            # leftovers of a killed unpack (never trusted: no marker), and a directory without its marker
            for entry in os.listdir(root):
                if entry.startswith(os.path.basename(place) + ".tmp-"):
                    shutil.rmtree(os.path.join(root, entry), ignore_errors=True)
            if os.path.isdir(place):
                shutil.rmtree(place, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            os.mkdir(tmp)
            _room(tmp, row)
            members = _extract(os.path.join(libdir, archive), row, tmp)
            src = os.path.abspath(libdir)
            for entry in sorted(os.listdir(src)):
                if entry.startswith(".") or entry == archive or entry in members:
                    continue
                os.symlink(os.path.join(src, entry), os.path.join(tmp, entry))
            _write_marker(os.path.join(tmp, marker), archive, row)
            try:
                os.rename(tmp, place)
            except OSError:
                if not os.path.exists(os.path.join(place, marker)):  # (no lock: another process finished first)
                    raise
                shutil.rmtree(tmp, ignore_errors=True)
        except PackedLibraryError:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        except OSError as e:
            shutil.rmtree(tmp, ignore_errors=True)
            raise _refusal(e, root, row, what) from None
        return place
    finally:
        if fd is not None:
            os.close(fd)


# ---- the steps


def _need_lzma(archive):
    if lzma is None:
        raise PackedLibraryError(
            "mojolearn: this Python has no lzma module (it was built without liblzma), so %s cannot be unpacked. Use a "
            "Python that has it (the python.org, conda, Homebrew and Linux distribution builds do; a Python built from "
            "source needs the liblzma headers, e.g. liblzma-dev or xz-devel, when it is built), or unpack the set once "
            "with such a Python (`mojolearn unpack-fast`, then this Python finds it), or choose an identical library "
            "(unset MOJOLEARN_LIB_NAME and MOJOLEARN_NUMERIC_MODE)" % archive)


def _room(where, row):
    need = int(row.get("unpacked_size") or sum(int(m.get("size", 0)) for m in row["members"]))
    try:
        free = shutil.disk_usage(where).free
    except OSError:
        return
    if free < need + (16 << 20):
        raise PackedLibraryError(
            "mojolearn: no room to unpack %s at %s: it needs %d MB, %d MB are free. Free space there, or set %s to a "
            "directory with room (or run `mojolearn unpack-fast --dir DIR` and set %s=DIR)"
            % (row["archive"], where, need >> 20, free >> 20, ENV_DIR, ENV_DIR))


def _refusal(error, place, row, what="the package's lib directory"):
    """A PackedLibraryError naming the place and the remedy for an OSError while unpacking."""
    archive = row.get("archive", "the packed set")
    if getattr(error, "errno", None) in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
        return PackedLibraryError(
            "mojolearn: no room to unpack %s at %s (%s): free space there, or set %s to a directory with room"
            % (archive, place, what, ENV_DIR))
    if getattr(error, "errno", None) in (errno.EACCES, errno.EPERM, errno.EROFS):
        return PackedLibraryError(
            "mojolearn: %s cannot be unpacked at %s (%s): no permission to write there. Set %s to a directory you can "
            "write, or run `mojolearn unpack-fast` once as a user who can write the package's lib directory"
            % (archive, place, what, ENV_DIR))
    return PackedLibraryError("mojolearn: %s could not be unpacked at %s (%s): %s" % (archive, place, what, error))


def _damaged(archive, why):
    return PackedLibraryError(
        "mojolearn: %s is not the archive this package was released with (%s). Reinstall the package that carries it "
        "(pip install --force-reinstall --no-deps mojolearn-nvidia on Linux, mojolearn on macOS)" % (archive, why))


def _extract(archive_path, row, dest):
    """Every member of the archive into `dest`, each checked against its sha256 and size in `row` and renamed into
    place from a part file of this process; the archive itself is checked whole first. Returns the member names."""
    name = os.path.basename(archive_path)
    _need_lzma(name)
    h, size = hashlib.sha256(), 0
    try:
        with open(archive_path, "rb") as fh:
            for block in iter(lambda: fh.read(CHUNK), b""):
                h.update(block)
                size += len(block)
    except OSError as e:
        raise _damaged(name, "it cannot be read: %s" % e) from None
    if size != row.get("size") or h.hexdigest() != row.get("sha256"):
        raise _damaged(name, "%d bytes of sha256 %s, columns.json names %s bytes of sha256 %s"
                       % (size, h.hexdigest()[:16], row.get("size"), str(row.get("sha256"))[:16]))
    want = {m["file"]: m for m in row["members"]}
    seen = []
    try:
        with lzma.open(archive_path, "rb") as xz, tarfile.open(fileobj=xz, mode="r|") as tar:
            for info in tar:
                member = info.name
                if member not in want or member in seen or not info.isreg():
                    raise _damaged(name, "it holds %r, which columns.json does not list" % member)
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
                        raise _damaged(name, "its member %s is not the bytes columns.json names" % member)
                    os.chmod(part, 0o755)
                    os.replace(part, os.path.join(dest, member))
                finally:
                    if os.path.lexists(part):
                        os.unlink(part)
                seen.append(member)
    except (lzma.LZMAError, EOFError, tarfile.TarError) as e:
        raise _damaged(name, "it does not decompress: %s" % e) from None
    # (an OSError of a write goes to the caller, which names its place: the package's lib/ falls back to the cache on
    # no permission, every other place refuses in words, _refusal)
    missing = sorted(set(want) - set(seen))
    if missing:
        raise _damaged(name, "it lacks %s" % ", ".join(missing[:4]))
    return set(seen)


def _write_marker(path, archive, row):
    part = "%s.part-%d" % (path, os.getpid())
    with open(part, "w") as fh:
        json.dump({"archive": archive, "sha256": row["sha256"], "members": len(row["members"])}, fh)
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
    the lock and the marker) to the RECORD of the installed wheel that lists `archive`, so `pip uninstall` removes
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


# ---- ahead of time (mojolearn unpack-fast)


def unpack_all(libdir, fast_dir=None, check=False):
    """Every packed set of `libdir` unpacked (`ensure`; `fast_dir` as MOJOLEARN_FAST_DIR), and with `check` every
    unpacked member re-read against its sha256. Returns [(archive, place, problems)]."""
    out = []
    for archive, row in sorted(pack_rows(libdir).items()):
        if not os.path.isfile(os.path.join(libdir, archive)):
            continue   # (a vendor package not installed)
        place = ensure(libdir, archive, fast_dir=fast_dir)
        problems = []
        if check:
            for m in row["members"]:
                path = os.path.join(place, m["file"])
                if not os.path.isfile(path):
                    problems.append("%s is missing" % path)
                elif _record_hash(path) != "sha256=" + base64.urlsafe_b64encode(
                        bytes.fromhex(m["sha256"])).rstrip(b"=").decode():
                    problems.append("%s is not the bytes columns.json names" % path)
        out.append((archive, place, problems))
    return out
