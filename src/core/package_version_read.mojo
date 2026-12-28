# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PACKAGE VERSION, READ AT RUN TIME (audit changed-only, 2026-12-10, D1).

WHY. The version was a comptime literal (core/member_schema_hash.mojo and core/member_schema_table.mojo
SCHEMA_PACKAGE_VERSION) in the closure of every family unit of a split build and written into saved states, so each
release moved every unit's key and bytes and the release's verify could never take a unit unchanged across a release
(tools/release_changed.py). The one literal is now core/package_version.mojo, imported by the C root
(capi/mojolearn_core_capi.mojo) ONLY; this module holds no version and every other reader calls `package_version()`.

WHERE THE ANSWER COMES FROM, in order:
  1. the process slot `MojolearnPackageVersionV1`, published by the C handshake (mojolearn_core_abi_version, which
     every adapter calls first and the Mojo adapter calls before a construction or a verify) through
     `package_version_publish`: one slot lookup and one acquire load per read after it;
  2. else, in a Mojolearn C library (this image is libmojolearn_core* or one of its units libmojolearn_unit_*): the
     FRONT's own exported `mojolearn_core_version` (the front is libmojolearn_core<suffix> in this image's directory,
     where tools/ops/capi_build.sh puts both; `suffix` as core/split_unit.mojo `_split_locate` reads it), called once,
     its answer published in the slot (the handle kept for the process, never closed);
  3. else (a program that compiled the core in and never called the handshake: a native test) PACKAGE_VERSION_UNKNOWN.
THE VERSION PROBE (lane reuse-probe, 2026-12-11; tools/release_changed.py THE VERSION PROBE): `package_version_probe`
REPLACES the published word for the rest of the process, so a verify run of the same bytes with only the version word
changed shows which lanes' digests cover the version. Only the C root's INTERNAL entry mojolearn_core_version_probe
calls it (tools/ops/core_verify_probe.py, once, after the handshake and before any lane); no product path does. Both
are ENFORCED (audit reuse-probe, 2026-12-11): the entry refuses without the environment word MOJOLEARN_VERSION_PROBE,
and the probe refuses once any reader of this process took the version (the latch `_TAKEN`).

COST. Read where a version is written: a save of a program or a recipe, a verify document or report, a capture, a
check's side, the runtime report, the citation. None of them is per row, per element, per batch or per step of a
fit, predict, transform or forward (the readers: core/citation_text.mojo, core/verify_documents.mojo,
core/verify_conformance.mojo, core/verify_profiles.mojo, core/runtime_fn_entry.mojo runtime_report_json,
autograd/session_member.mojo program save, autograd/model_verify_entry.mojo, autograd/hf_catalog_verify.mojo,
recipe/recipe_run_entry.mojo, recipe/check_entry.mojo, transformer/verify_lm_capture.mojo,
sequence/sequential_member.mojo verify report). The first read of a process without the handshake opens the front once
under the slot's lock. Serial by nature: one word of metadata.

The schema hash is read at run time too, per image (`schema_hash`: THE SCHEMA HASH, READ AT RUN TIME, below). The CPU
column's library a GPU column compares itself with is found here too (`cpu_library_path`), by the same location of
this image's front (dladdr), so an install that sets no variable finds it in the directory the library was loaded from.

Imports no family and no generated module (a leaf: the C root and every unit may import it)."""
from std.atomic import Atomic, Ordering
from std.ffi import OwnedDLHandle, c_int, external_call
from std.os import getenv
from std.os.path import exists
from std.sys.info import CompilationTarget
from core.shared_slot import SharedSlot, shared_slot_wait_lock, shared_slot_unlock

#: What a program that compiled the core in and never published the version reads (module note, 3).
comptime PACKAGE_VERSION_UNKNOWN = "unknown"

comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _AnchorCall = def(Int) thin abi("C") -> Int
comptime _C3 = def(Int, Int, Int) thin abi("C") -> Int
#: room for the front's answer (a version line; mojolearn_core_version refuses a short buffer and writes nothing)
comptime _VERSION_ROOM = 256


#: `words[_TAKEN]`: 1 once any reader took the version (`package_version`) or a probe replaced it: THE PROBE'S LATCH
#: (audit reuse-probe, 2026-12-11; `package_version_probe`). An EXTENSION of an unchanged layout (the List's length
#: 2 -> 3, size_of unchanged; core/shared_slot.mojo SHARED_SLOT_PUBLISHED's rule): a slot made by an image without it
#: has length 2, and then the probe refuses.
comptime _TAKEN = 2


struct PackageVersionWord(Defaultable, Movable):
    """`words[0]` the lock word, `words[1]` 1 once `text[0]` holds the version (release store, acquire load),
    `words[2]` the probe's latch (`_TAKEN`); `libraries` the front's handle when this process opened it to ask (never
    closed)."""
    var words: List[Int64]
    var text: List[String]
    var libraries: List[OwnedDLHandle]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.words = List[Int64](length=3, fill=Int64(0))
        self.text = List[String](length=1, fill=String(""))
        self.libraries = List[OwnedDLHandle]()


comptime _SLOT = SharedSlot[PackageVersionWord, "MojolearnPackageVersionV1", 1]
comptime _VersionPtr = Pointer[PackageVersionWord, MutUntrackedOrigin]


def _package_version_anchor(word: Int) abi("C") -> Int:
    """A function of THIS image: dladdr of its address names the file this code was loaded from."""
    return word


def _c_text(address: Int, limit: Int) -> String:
    """A NUL-ended C text at `address`, at most `limit` bytes. Once per process."""
    var bytes = List[UInt8]()
    if address == 0:
        return String("")
    var p = _U8P(unsafe_from_address=address)
    var i = 0
    while i < limit and p[unsafe_offset=i] != 0:  # small-loop(bytes of one path or one version, once per process)
        bytes.append(p[unsafe_offset=i])
        i += 1
    var text = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    _ = len(bytes)
    return text^


def _image_anchor() -> Int:
    """The address of `_package_version_anchor` in THIS image: one per loaded library or program."""
    var anchor: _AnchorCall = _package_version_anchor
    var code = Pointer(to=anchor).unsafe_bitcast[Int]()[]
    _ = anchor
    return code


def _own_path() -> String:
    """The file this code was loaded from (dladdr of `_package_version_anchor`); "" when it cannot be located."""
    var code = _image_anchor()
    var info = Array[Int, 4](uninitialized=True)  # Dl_info: dli_fname, dli_fbase, dli_sname, dli_saddr
    var found = external_call["dladdr", c_int](_U8P(unsafe_from_address=code), info.unsafe_ptr())
    if found == 0 or info[0] == 0:
        return String("")
    return _c_text(info[0], 4096)


def library_file_path() -> String:
    """The file this image was loaded from (`_own_path`: dladdr of this module's anchor; the library itself in a C
    library, the program in a program); "" when it cannot be located. Read once per question, never in a loop (lane
    w526: core/verify_scratch.mojo `verify_models_path` finds the package's models directory beside the library's)."""
    return _own_path()


def _front_path(own: String) -> String:
    """The front library beside this image (module note, 2): this file itself when it is libmojolearn_core*, the
    libmojolearn_core<suffix> of its directory when it is a unit libmojolearn_unit_<unit><suffix>; "" otherwise (a
    program)."""
    var slash = own.rfind("/")
    var directory = String(own[byte=0:slash]) if slash >= 0 else String(".")
    var name = String(own[byte=slash + 1 : own.byte_length()]) if slash >= 0 else own.copy()
    if name.startswith("libmojolearn_core"):
        return own.copy()
    if name.startswith("libmojolearn_unit_"):
        # a unit's own name has no '_' (tools/ops/capi_split.py refuses one that has): the suffix starts at the next
        # '_' or '.' after the prefix (core/split_unit.mojo `_split_locate`)
        var at = 18
        var bytes = name.as_bytes()
        while at < len(bytes) and bytes[at] != UInt8(ord("_")) and bytes[at] != UInt8(ord(".")):  # small-loop(bytes of one name)
            at += 1
        return directory + "/libmojolearn_core" + String(name[byte=at : name.byte_length()])
    return String("")


def _ask_front(slot: _VersionPtr) -> String:
    """The front's mojolearn_core_version (module note, 2), or "" when this image is no Mojolearn library or the front
    does not answer. Under the slot's lock, once per process."""
    var path = _front_path(_own_path())
    if path.byte_length() == 0:
        return String("")
    var flags = 2  # RTLD_NOW | RTLD_LOCAL (Linux RTLD_LOCAL is 0): the front is already loaded, this takes its handle
    comptime if CompilationTarget.is_macos():
        flags = 2 | 4
    try:
        var library = OwnedDLHandle(path, flags=flags)
        var found = library.get_symbol[UInt8]("mojolearn_core_version")
        var address = Int(found.value()) if found else 0
        slot[].libraries.append(library^)
        if address == 0:
            return String("")
        var buf = List[UInt8](length=_VERSION_ROOM, fill=UInt8(0))
        var length = Int(0)
        var word = address
        var callee = Pointer(to=word).unsafe_bitcast[_C3]()[]
        _ = word
        var rc = callee(Int(buf.unsafe_ptr()), _VERSION_ROOM, Int(Pointer(to=length)))
        var text = _c_text(Int(buf.unsafe_ptr()), _VERSION_ROOM) if rc == 0 else String("")
        _ = len(buf)  # read through its address by the call above (AGENTS.md part 6)
        _ = length
        return text^
    except:
        return String("")


def package_version_publish(text: String):
    """THE C HANDSHAKE'S PUBLICATION (capi/mojolearn_core_capi.mojo mojolearn_core_abi_version): the version into the
    process slot, once per process (the first publisher wins; a later call is one slot lookup and one acquire load).
    Never raises: without the slot a reader asks the front (module note, 2)."""
    try:
        var slot = _SLOT.get_or_create_ptr()
        var words = rebind[_WordPtr](slot[].words.unsafe_ptr())
        if Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(1)) != 0:
            return
        shared_slot_wait_lock(words)
        if Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(1)) == 0:
            slot[].text[0] = text.copy()
            Atomic.store[ordering=Ordering.RELEASE](words.unsafe_offset(1), Int64(1))
        shared_slot_unlock(words)
    except:
        return


def package_version_probe(text: String) -> String:
    """THE VERSION PROBE's word (module note): `text` replaces the published version, published or not, so every later
    `package_version()` of this process answers it (the handshake's later publications keep it: the first publisher
    wins and this one counts as published). "" when done, else the refusal in words.

    ENFORCED, NOT BY CONVENTION (audit reuse-probe, 2026-12-11): a ONE-WAY LATCH, `words[_TAKEN]`, set by every reader
    (`package_version`) before it reads the word and by the probe itself. The probe refuses once it is set: once any
    lane, save, report, citation or earlier probe of this process took the version, the word is never replaced (a
    lane's digest can never mix two words, and a second probe is refused). No reader is ever racing the replacement:
    under the slot's lock the probe first clears the published word, THEN reads the latch; a reader sets the latch,
    THEN reads the published word (all four sequentially consistent). Either the reader's latch comes first in that
    order (the probe sees it and refuses, writing nothing) or the probe's clear does (the reader sees the word
    unpublished and takes the locked path, which waits for the probe to finish). Nothing is added to a product read
    but the latch's one load (and one store, once per process)."""
    try:
        var slot = _SLOT.get_or_create_ptr()
        if len(slot[].words) <= _TAKEN:
            return String("the process's version slot was made by an image without the probe's latch (another build)")
        var words = rebind[_WordPtr](slot[].words.unsafe_ptr())
        shared_slot_wait_lock(words)
        var was = Atomic.load[ordering=Ordering.SEQUENTIAL](words.unsafe_offset(1))
        Atomic.store[ordering=Ordering.SEQUENTIAL](words.unsafe_offset(1), Int64(0))
        if Atomic.load[ordering=Ordering.SEQUENTIAL](words.unsafe_offset(_TAKEN)) != 0:
            Atomic.store[ordering=Ordering.SEQUENTIAL](words.unsafe_offset(1), was)
            shared_slot_unlock(words)
            return String("the version was already read in this process (a verify test, a save, a report, a citation or an "
                + "earlier probe): the probe runs first, once, or not at all")
        slot[].text[0] = text.copy()
        Atomic.store[ordering=Ordering.SEQUENTIAL](words.unsafe_offset(_TAKEN), Int64(1))
        Atomic.store[ordering=Ordering.SEQUENTIAL](words.unsafe_offset(1), Int64(1))
        shared_slot_unlock(words)
        return String("")
    except:
        return String("the process's version slot could not be reached")


def package_version() -> String:
    """The package version of the Mojolearn C library this process runs (module note): the published slot, else the
    front's mojolearn_core_version (published for the next read), else PACKAGE_VERSION_UNKNOWN. Never raises; read at
    save, verify, report and citation time only."""
    try:
        var slot = _SLOT.get_or_create_ptr()
        var words = rebind[_WordPtr](slot[].words.unsafe_ptr())
        # THE PROBE'S LATCH (`package_version_probe`): taken BEFORE the published word is read (sequentially
        # consistent, the probe's order reversed); one load, and one store once per process
        if len(slot[].words) > _TAKEN and Atomic.load[ordering=Ordering.SEQUENTIAL](words.unsafe_offset(_TAKEN)) == 0:
            Atomic.store[ordering=Ordering.SEQUENTIAL](words.unsafe_offset(_TAKEN), Int64(1))
        if Atomic.load[ordering=Ordering.SEQUENTIAL](words.unsafe_offset(1)) != 0:
            return slot[].text[0].copy()
        shared_slot_wait_lock(words)
        if Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(1)) == 0:
            var asked = _ask_front(slot)
            if asked.byte_length() > 0:
                slot[].text[0] = asked^
                Atomic.store[ordering=Ordering.RELEASE](words.unsafe_offset(1), Int64(1))
        var published = Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(1)) != 0
        var out = slot[].text[0].copy() if published else String(PACKAGE_VERSION_UNKNOWN)
        shared_slot_unlock(words)
        return out^
    except:
        return String(PACKAGE_VERSION_UNKNOWN)


# ---- THE SCHEMA HASH, READ AT RUN TIME (2026-12-15) ------------------------------------------------------------------
#
# WHY. The schema hash was the comptime word of core/member_schema_hash.mojo (generated from core/schema/*.json) in
# the closure of every unit reaching the state blob (core/member_meta_archive.mojo), the column forward
# (core/column_forward.mojo), the runtime report (core/runtime_fn_entry.mojo) or the language-model capture
# (transformer/verify_lm_capture.mojo): one estimator's or one function's schema mark rebuilt every such unit (CPU check
# cpc1-0029 rebuilt 10 of 26 units, part of them for this word alone). Those readers now call `schema_hash()`, which
# answers THIS image's front's `mojolearn_core_schema_hash` (the C root's word, core/member_schema_table.mojo SCHEMA_HASH: the
# same generated number the old constant held, so every saved blob, refusal, report and capture digest is unchanged).
#
# PER IMAGE, NOT PER PROCESS: a GPU library and the CPU library may run in one process (core/column_forward.mojo), and
# the column forward refuses another library whose schema is not this one's. So the answer is this image's own front
# (`_front_path`: the image itself when it is libmojolearn_core*, the libmojolearn_core<suffix> beside it when it is a
# unit), never a word another library published. Kept per image in the process slot `MojolearnSchemaHashV1`, keyed by
# the image's anchor address (`_image_anchor`), so the front is opened and asked once per image.
#
# A CHECK PROGRAM (tools/ops/check_overlay.py THE RUN DIRECTORY) is hard-linked under the front's name beside the built
# units, and a program cannot be opened as a library, so it and its units cannot ask that front. On a device column
# the run directory also links the CPU column's front (libmojolearn_core<ext>, built from the same checkout and judged
# by the checks' library keys), and the program and its units take that front's word: the word a GPU library of the
# build answers, so a blob the program writes still loads in the CPU library and the column forward still compares
# words. On the CPU column (no other front) and in a program with no Mojolearn name (a whole-core check) every image
# of the program reads SCHEMA_HASH_UNKNOWN: its blobs round-trip, and no other library is beside it to forward to.
#
# COST. A read is one slot lookup, one uncontended lock and a scan of the few images that asked (a front and its
# units); the first read of an image opens its front once. Read where the old code used the word: a state blob's save
# and load (once per pickle, once per nested estimator of another library), a column library's opening (once per
# process per target), the runtime report and a capture's source digest. None of them is per row, per element, per
# batch or per step of a fit, predict, transform or forward.

#: What an image no Mojolearn front answers for reads (a CPU-column or whole-core check program, above): no library's
#: word, so its own blobs round-trip and every library refuses them.
comptime SCHEMA_HASH_UNKNOWN: Int = 0
comptime _C0 = def() thin abi("C") -> Int


struct SchemaHashWords(Defaultable, Movable):
    """`words[0]` the lock word; `images[i]` the anchor address of an image of this process that asked and `hashes[i]`
    its front's word; `libraries` the fronts this process opened to ask (never closed)."""
    var words: List[Int64]
    var images: List[Int]
    var hashes: List[Int]
    var libraries: List[OwnedDLHandle]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.words = List[Int64](length=1, fill=Int64(0))
        self.images = List[Int]()
        self.hashes = List[Int]()
        self.libraries = List[OwnedDLHandle]()


comptime _HASH_SLOT = SharedSlot[SchemaHashWords, "MojolearnSchemaHashV1", 1]
comptime _HashPtr = Pointer[SchemaHashWords, MutUntrackedOrigin]


def _schema_hash_of(slot: _HashPtr, path: String, mut answered: Bool) -> Int:
    """The mojolearn_core_schema_hash of the Mojolearn front at `path` (`answered` True), or SCHEMA_HASH_UNKNOWN when
    there is none or it does not answer (`answered` False). Under the slot's lock, once per image."""
    answered = False
    # a path with a directory only: a bare name would be looked up on the library search path (a program started by
    # its bare name has that as its dladdr name), which can hold another build's front
    if path.byte_length() == 0 or path.rfind("/") < 0:
        return SCHEMA_HASH_UNKNOWN
    var flags = 2  # RTLD_NOW | RTLD_LOCAL (Linux RTLD_LOCAL is 0): the front is already loaded, this takes its handle
    comptime if CompilationTarget.is_macos():
        flags = 2 | 4
    try:
        var library = OwnedDLHandle(path, flags=flags)
        var found = library.get_symbol[UInt8]("mojolearn_core_schema_hash")
        var address = Int(found.value()) if found else 0
        slot[].libraries.append(library^)
        if address == 0:
            return SCHEMA_HASH_UNKNOWN
        var word = address
        var callee = Pointer(to=word).unsafe_bitcast[_C0]()[]
        _ = word
        answered = True
        return callee()
    except:
        return SCHEMA_HASH_UNKNOWN


def _cpu_front_beside(front: String) -> String:
    """The CPU column's front in the directory of `front` (libmojolearn_core and the extension alone); "" when `front`
    is that file itself."""
    var slash = front.rfind("/")
    var dot = front.rfind(".")
    if slash < 0 or dot <= slash:
        return String("")
    var cpu = String(front[byte=0 : slash + 1]) + "libmojolearn_core" + String(front[byte=dot : front.byte_length()])
    if cpu == front:
        return String("")
    return cpu^


def cpu_library_path(given: String) raises -> String:
    """THE CPU COLUMN'S LIBRARY that a GPU column's library compares itself with (core/verify_documents.mojo
    verify_cross_check, recipe/check_entry.mojo, recipe/recipe_run_entry.mojo): `given` (the call's `library`), else
    libmojolearn_core in the directory $MOJOLEARN_LIB_DIR names (a library of your own), else the libmojolearn_core
    beside this image's front, in the directory the library was loaded from (dladdr of this image), when that file is
    there: an install with no variable set (the Julia package's artifacts, the Homebrew keg, the release's native
    archive) keeps the CPU library in the same directory as the GPU libraries. "" when none names one, and on the CPU
    column's own library (no other library to compare with). Read once per cross-check, never in a loop."""
    if given.byte_length() > 0:
        return given.copy()
    var root = String(getenv("MOJOLEARN_LIB_DIR", ""))
    if root.byte_length() > 0:
        comptime if CompilationTarget.is_macos():
            return root + "/libmojolearn_core.dylib"
        else:
            return root + "/libmojolearn_core.so"
    var beside = _cpu_front_beside(_front_path(_own_path()))
    if beside.byte_length() == 0 or not exists(beside):
        return String("")
    return beside^


def schema_hash() -> Int:
    """The schema hash of the Mojolearn C library this code belongs to (THE SCHEMA HASH, READ AT RUN TIME, above): its
    front's mojolearn_core_schema_hash, asked once per image; SCHEMA_HASH_UNKNOWN in a program with no front. Never
    raises."""
    try:
        var slot = _HASH_SLOT.get_or_create_ptr()
        var image = _image_anchor()
        var words = rebind[_WordPtr](slot[].words.unsafe_ptr())
        shared_slot_wait_lock(words)
        var answer: Int = SCHEMA_HASH_UNKNOWN
        var found = False
        for i in range(len(slot[].images)):  # small-loop(the images of this process that asked: a front and its units)
            if slot[].images[i] == image:
                answer = slot[].hashes[i]
                found = True
                break
        if not found:
            # this image's front; when it cannot answer (a check program standing in as a device column's front: a
            # program is not a library to open), the CPU column's front beside it, which the run directory links
            var front = _front_path(_own_path())
            var answered = False
            answer = _schema_hash_of(slot, front, answered)
            if not answered and front.byte_length() > 0:
                answer = _schema_hash_of(slot, _cpu_front_beside(front), answered)
            slot[].images.append(image)
            slot[].hashes.append(answer)
        shared_slot_unlock(words)
        return answer
    except:
        return SCHEMA_HASH_UNKNOWN
