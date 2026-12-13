# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Who a loaded image is, as a typed record (lane IDR, wave 6, 2026-12-05).

A door that holds a sibling image (a Python module object handed to it by the package's connection) used to ask
that image who it is by calling its compiled exports BY NAME with boxed values: `<stem>_vendor`,
`<stem>_numeric_mode`, `mamba1_profile`, `transformer_arithmetic_profile(_changed)`, and the capsule factories
`<x>_api_v1`. Every answer is a compile-time constant of that image. Now each image that is asked publishes those
answers ONCE, at module init, as an `ImageIdentity` in the process-wide registry below (one registration line in
its entry binding: bindings/image_identity_pack.mojo `image_identity_register`), and a door reads the record
instead of calling the exports.

HOW A DOOR FINDS THE RECORD: by the address of the module object it already holds. The image registers the object
its module body returned (the one CPython hands to the package), and the registry keeps one strong reference to it
for the process (taken by `image_identity_register`, never released), so that address cannot be reused by another
object while the record exists: an address match IS that module. A door holding anything else (a namespace that
carries entries, a module object that did not register, an image built before this record existed) finds no
record and takes the old by-name path, unchanged: nothing the old code accepted is refused.

WHAT A RECORD SAYS, field for export (the values are what the exports return, built by the same expressions):
  stems / vendor / mode   `<stem>_vendor` (`entry_vendor`: COMPILED_VENDOR; `entry_host_vendor`: "cpu") and
                          `<stem>_numeric_mode` (GLOBAL_NUMERIC_MODE), for each stem in `stems`, and only those
  IMAGE_FACT_MAMBA1_PROFILE                 the image registers `mamba1_profile`; its value `mamba1_profile`
  IMAGE_FACT_TRANSFORMER_PROFILE            it registers `transformer_arithmetic_profile`; `transformer_profile`
  IMAGE_FACT_TRANSFORMER_PROFILE_CHANGED    it registers `transformer_arithmetic_profile_changed`;
                                            `transformer_profile_changed`
  providers               for each capsule factory `<x>_api_v1` it registers: the factory's export name, the ABI
                          name, and the two addresses its capsule carries (the table entries and the NUL-terminated
                          ABI name, both in the image's own process-lifetime table slot), so a door builds the same
                          provider without calling the factory.

Read once per model construction or per connection by the doors that ask (never per call of a kernel, layer or
token). Publication and reads take the registry's lock word; both happen with the GIL held anyway (module init,
UNPACK). THE RULE of core/shared_slot.mojo: bump the slot name's V<n> and its version together on any field change
of `ImageIdentityRegistry`, `ImageIdentity` or `ImageProvider`.

Typed Mojo only, no Python import."""
from std.os import abort
from std.sys.info import size_of
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR

comptime IMAGE_FACT_MAMBA1_PROFILE = 1
comptime IMAGE_FACT_TRANSFORMER_PROFILE = 2
comptime IMAGE_FACT_TRANSFORMER_PROFILE_CHANGED = 4


struct ImageProvider(Copyable, Movable):
    """One capsule factory of an image, as the capsule it returns: `table` is the address its capsule points at
    (the image's table entries), `name` the address of the capsule name (the table's ABI name)."""

    var factory: String
    var abi: String
    var table: Int
    var name: Int

    def __init__(out self, factory: String, abi: String, table: Int, name: Int):
        self.factory = factory.copy()
        self.abi = abi.copy()
        self.table = table
        self.name = name


struct ImageIdentity(Copyable, Defaultable, Movable):
    """What one image answers about itself (the module docstring maps each field to its export)."""

    var module: Int
    var stems: String
    var vendor: String
    var mode: Int
    var facts: Int
    var mamba1_profile: Int
    var transformer_profile: String
    var transformer_profile_changed: Bool
    var providers: List[ImageProvider]

    def __init__(out self):
        # An empty record (a door's local before a read): it answers for no stem.
        self.module = 0
        self.stems = String("")
        self.vendor = String("")
        self.mode = -1
        self.facts = 0
        self.mamba1_profile = 0
        self.transformer_profile = String("")
        self.transformer_profile_changed = False
        self.providers = List[ImageProvider]()

    def __init__(out self, host: Bool, stems: String):
        """The record of the image this code is compiled into: `host` True for an image whose vendor exports are
        `entry_host_vendor` ("cpu"), False for `entry_vendor` (COMPILED_VENDOR). `stems`: the comma-separated
        stems of its `<stem>_vendor` / `<stem>_numeric_mode` exports."""
        self.module = 0
        self.stems = String(",") + stems + String(",")
        self.vendor = String("cpu") if host else String(COMPILED_VENDOR)
        self.mode = GLOBAL_NUMERIC_MODE
        self.facts = 0
        self.mamba1_profile = 0
        self.transformer_profile = String("")
        self.transformer_profile_changed = False
        self.providers = List[ImageProvider]()


def _image_identity_record_layout() -> Int:
    """The sizes of the two record structs, as one word (record size in bits 20 and up, provider size below)."""
    return (size_of[ImageIdentity]() << 20) | size_of[ImageProvider]()


struct ImageIdentityRegistry(Defaultable, Movable):
    var synchronization: List[Int64]
    var records: List[ImageIdentity]
    # The creating image's `_image_identity_record_layout()`. The slot's layout word folds in the size of THIS
    # struct only, which no field change of `ImageIdentity` or `ImageProvider` moves (two Lists and an Int), so
    # the record layout is checked here too (lane AIDR, V2): an image whose record structs differ in size stops
    # with the slot's own refusal instead of reading another binary's records. A same-size field change is still
    # caught only by THE RULE's rename.
    var record_layout: Int

    def __init__(out self):
        # Side-effect free even when the slot's first creation races (core/shared_slot.mojo).
        self.synchronization = List[Int64](length=1, fill=0)
        self.records = List[ImageIdentity]()
        self.record_layout = _image_identity_record_layout()


comptime IMAGE_IDENTITY_REGISTRY = SharedSlot[ImageIdentityRegistry, "MojolearnImageIdentityV2", 2]


def _image_identity_registry() raises -> UnsafePointer[ImageIdentityRegistry, MutUntrackedOrigin]:
    """The process registry, after its layout word (SharedSlot) and its record layout (one compare) are checked."""
    var slot = IMAGE_IDENTITY_REGISTRY.get_or_create_ptr()
    if slot[].record_layout != _image_identity_record_layout():
        abort(String("mojolearn: mixed binary versions (MojolearnImageIdentityV2 records)"))
    return slot


def image_identity_gpu(stems: String) -> ImageIdentity:
    """An image whose vendor exports are `entry_vendor` (COMPILED_VENDOR) and mode exports GLOBAL_NUMERIC_MODE."""
    return ImageIdentity(False, stems)


def image_identity_host(stems: String) -> ImageIdentity:
    """An image whose vendor exports are `entry_host_vendor` ("cpu") and mode exports GLOBAL_NUMERIC_MODE."""
    return ImageIdentity(True, stems)


def image_identity_provider(mut record: ImageIdentity, factory: String, mut name: String,
                            entries: List[NativeDescriptorCall]):
    """Add the capsule factory `factory` whose table is (`name`, `entries`): the image's own table slot fields,
    passed by reference, the two the factory hands to PyCapsule_New. The NUL-terminated name is taken by the same
    call the factory makes, so both see one address; the slot lives for the process."""
    var table = Int(entries.unsafe_ptr())
    var address = Int(name.as_c_string_slice().unsafe_ptr())
    record.providers.append(ImageProvider(factory, name, table, address))


def _stem_listed(stems: String, stem: String) -> Bool:
    """True when `stem` is one of the comma-delimited names of `stems` (",a,b,"), compared byte by byte with no
    allocation (doors may ask once per call)."""
    var s = stems.as_bytes()
    var t = stem.as_bytes()
    var n = len(s)
    var m = len(t)
    for i in range(n):  # small-loop(the bytes of an image's few stem names)
        if s[i] != UInt8(44) or i + 1 + m >= n:
            continue
        var same = True
        for j in range(m):  # small-loop(the bytes of one stem name)
            if s[i + 1 + j] != t[j]:
                same = False
                break
        if same and s[i + 1 + m] == UInt8(44):
            return True
    return False


@always_inline
def image_identity_answers(record: ImageIdentity, stem: String) -> Bool:
    """True when the record answers for `<stem>_vendor` / `<stem>_numeric_mode` (the image registers both)."""
    return record.module != 0 and _stem_listed(record.stems, stem)


@always_inline
def image_identity_has(record: ImageIdentity, fact: Int) -> Bool:
    """True when the image registers the export of IMAGE_FACT_* `fact`."""
    return record.module != 0 and (record.facts & fact) != 0


def image_identity_words(module: Int, stem: String, mut vendor: String, mut mode: Int) -> Bool:
    """What `<stem>_vendor` and `<stem>_numeric_mode` of the module at address `module` answer, read in place
    under the lock (no record copy; `vendor` receives a copy of the text). False, with `vendor` and `mode` left as
    they were, when the module published no record or its record does not answer `stem`."""
    if module == 0:
        return False
    var found = False
    try:
        var slot = _image_identity_registry()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        for i in range(len(slot[].records)):  # small-loop(published images: one record per loaded image)
            if slot[].records[i].module == module:
                if _stem_listed(slot[].records[i].stems, stem):
                    vendor = slot[].records[i].vendor.copy()
                    mode = slot[].records[i].mode
                    found = True
                break
        shared_slot_unlock(lock)
    except:
        return False
    return found


def image_identity_gpu_word(module: Int) -> Int:
    """1 when the module at address `module` published a record whose vendor is a GPU API ("metal", "cuda",
    "hip"), 0 when it is "cpu" or "none", -1 when the module published no record. Read once per provider
    connection (lane device-lock: whether the provider's calls hold the device-work lock); no allocation."""
    if module == 0:
        return -1
    var word = -1
    try:
        var slot = _image_identity_registry()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        for i in range(len(slot[].records)):  # small-loop(published images: one record per loaded image)
            if slot[].records[i].module == module:
                ref v = slot[].records[i].vendor
                word = 1 if (v == "metal" or v == "cuda" or v == "hip") else 0
                break
        shared_slot_unlock(lock)
    except:
        return -1
    return word


def image_identity_mode(module: Int, stem: String) -> Int:
    """What `<stem>_numeric_mode` of the module at address `module` answers, read in place with no allocation;
    -1 when the module published no record or its record does not answer `stem`."""
    if module == 0:
        return -1
    var mode = -1
    try:
        var slot = _image_identity_registry()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        for i in range(len(slot[].records)):  # small-loop(published images: one record per loaded image)
            if slot[].records[i].module == module:
                if _stem_listed(slot[].records[i].stems, stem):
                    mode = slot[].records[i].mode
                break
        shared_slot_unlock(lock)
    except:
        return -1
    return mode


comptime IMAGE_PROVIDER_NO_RECORD = -1     # the module published no record
comptime IMAGE_PROVIDER_ABSENT = 0         # its record names no such factory (the image does not register it)
comptime IMAGE_PROVIDER_FOUND = 1          # found, under the ABI name the caller asked for
comptime IMAGE_PROVIDER_ABI_DIFFERS = 2    # found, under another ABI name (the capsule check would refuse it)


@fieldwise_init
struct ImageProviderWords(Copyable, Movable):
    """A capsule factory of a published image, as the words a door needs: `status` (IMAGE_PROVIDER_*), and for a
    found factory the two addresses its capsule carries."""

    var status: Int
    var table: Int
    var name: Int


def image_identity_provider_words(module: Int, factory: String, abi: String) -> ImageProviderWords:
    """The capsule factory `factory` of the module at address `module`, read in place under the lock: no record
    copy and no allocation, so a door may ask once per call where its old by-name lookup ran once per call."""
    var words = ImageProviderWords(IMAGE_PROVIDER_NO_RECORD, 0, 0)
    if module == 0:
        return words^
    try:
        var slot = _image_identity_registry()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        for i in range(len(slot[].records)):  # small-loop(published images: one record per loaded image)
            if slot[].records[i].module == module:
                words.status = IMAGE_PROVIDER_ABSENT
                for j in range(len(slot[].records[i].providers)):  # small-loop(an image's capsule factories, at most four)
                    if slot[].records[i].providers[j].factory == factory:
                        words.status = IMAGE_PROVIDER_FOUND if slot[].records[i].providers[j].abi == abi else IMAGE_PROVIDER_ABI_DIFFERS
                        words.table = slot[].records[i].providers[j].table
                        words.name = slot[].records[i].providers[j].name
                        break
                break
        shared_slot_unlock(lock)
    except:
        pass
    return words^


@always_inline
def image_identity_provider_entry(words: ImageProviderWords) -> NativeDescriptorCall:
    """The table entry a found factory's capsule points at (what `PyCapsule_GetPointer` returns, read)."""
    return MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=words.table)[0]


def image_identity_publish(var record: ImageIdentity) raises:
    """Publish an image's record under `record.module` (module init, once per module object). A second record for
    the same address replaces the first: the address is pinned, so it is the same module."""
    if record.module == 0:
        raise Error("image identity: a record needs its module address")
    var slot = _image_identity_registry()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    for i in range(len(slot[].records)):  # small-loop(published images: one record per loaded image)
        if slot[].records[i].module == record.module:
            slot[].records[i] = record^
            shared_slot_unlock(lock)
            return
    slot[].records.append(record^)
    shared_slot_unlock(lock)


def image_identity_read(module: Int, mut record: ImageIdentity) -> Bool:
    """Copy the record published for the module at address `module` into `record`; False (and `record` left as
    it was) when that module published none."""
    if module == 0:
        return False
    try:
        var slot = _image_identity_registry()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        var found = False
        for i in range(len(slot[].records)):  # small-loop(published images: one record per loaded image)
            if slot[].records[i].module == module:
                record = slot[].records[i].copy()
                found = True
                break
        shared_slot_unlock(lock)
        return found
    except:
        return False
