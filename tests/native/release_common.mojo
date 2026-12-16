# SPDX-License-Identifier: Apache-2.0
"""WHAT THE RELEASE CHECKS SHARE (2026-12-15; helper module, no `main`). The four release checks (the files of
tests/native/ whose marker carries `release`: release_multi_gpu_check, release_tree_import_check, release_byte_lm_check,
release_pretrained_check; tools/ops/native_checks_report.py RELEASE_WORD) run at the release tier only. Like every
linked check they reach the product through the built C library's functions (mojo_api), and compile no core module.

THE RECORDED REFERENCE (the byte LM's trajectory and the pretrained networks' outputs). Their claim is the same bits on
every column, CPU included (AGENTS.md part 2 "Identity and bits"), so each such check compares its digests with one
reference file, recorded once from the CPU column and kept in the repository beside the check
(tests/native/fixtures/release_references/<name>.tsv: one `<case>\t<sha256>` line per digest, `#` comment lines).
- A digest the file holds must be equal: a differing one fails the check, named.
- A digest the file does not hold fails the check (red, never skipped), unless the check runs in RECORD MODE:
  MOJOLEARN_RELEASE_RECORD=1, on the CPU column only (a GPU column refuses to record), which writes the file whole in
  place (the checkout the check runs in: it is run from the repository root), writes the same file into NC_CHECK_KEEP
  (tools/ops/native_testsuite.sh `run`: <results>/logs/<check>.kept/<name>.tsv, so it comes home with the job's
  results; `tools/cpu_central.sh check <sha> native --filter <check> --record-references` passes the switch) and prints
  every line as `REFERENCE\t<case>\t<sha256>` so the lines also reach the job's log. A recording run ends RED ("RECORDED
  ..., not compared"): it compared nothing, so it never becomes a passed row. The orchestrator commits the file; that
  moves the check's key, and the next run compares against it. Bits may change between versions: a reference is recorded again at a release whose code changed
  the bits, on the CPU column first, never from a GPU column to make it pass.
- WHAT IT IS (`reference_kind`, said in every recorded file and every comparison's log line): a same-bits reference,
  recorded from Mojolearn's own run on the CPU column, so it shows that every column gives the CPU column's bits; it is
  not correctness evidence (AGENTS.md part 2: fresh reference hashes are not independent correctness evidence). The
  correctness of these runs rests elsewhere: the byte LM's continuation and comparator control
  (release_byte_lm.mojo), the saved network's own replay against its sidecar (release_pretrained.mojo), the tree models
  against their libraries' own margins (release_tree_import.mojo, an outside source).
"""
from std.os import getenv, mkdir
from std.os.path import exists, isdir
from checks.native_tests.testsuite_base import require
from native.parity_a_files import write_text, sha256_hex
from mojo_api.capi_extern import VENDOR_CPU
from mojo_api.capi_pack import core_column

comptime RELEASE_REFERENCES = "tests/native/fixtures/release_references"
comptime RELEASE_RECORD_ENV = "MOJOLEARN_RELEASE_RECORD"
#: what a recorded reference is, in the words every comparison and every recorded file carries (module note)
def reference_kind() -> String:
    return (String("a same-bits reference recorded from Mojolearn's own CPU column: it shows the same bits on every ")
            + "column, it is not evidence that the answer is correct")


def require_file(path: String) raises:
    """A missing file is refused naming it: a release check is red, never skipped, when a required file is absent."""
    require(exists(path), "the required file " + path + " is absent")


def read_text(path: String) raises -> String:
    """The whole (text) file; a missing file is refused naming it (`require_file`)."""
    require_file(path)
    with open(path, "r") as fh:
        return fh.read()


def text_lines(text: String) -> List[String]:
    """The lines of `text`, each stripped of spaces and a carriage return; empty lines dropped."""
    var acc = List[String]()
    var parts = text.split("\n")
    for i in range(len(parts)):  # small-loop(a fixture's lines)
        var line = String(String(parts[i]).strip())
        if line.byte_length() > 0:
            acc.append(line^)
    return acc^


def column_is_cpu() raises -> Bool:
    """True when the linked library is the CPU column (mojolearn_core_column's vendor word)."""
    return core_column()[1] == VENDOR_CPU


def column_name() raises -> String:
    """The linked library's column in words, for messages."""
    var vendor = core_column()[1]
    if vendor == VENDOR_CPU:
        return String("cpu")
    return String("gpu vendor ") + String(vendor)


def digest_bytes(data: List[UInt8]) -> String:
    """SHA-256 of an output's bytes, 64 lowercase hex digits (the check's own codec: native.parity_a_files)."""
    return sha256_hex(data)


struct Digests(Movable):
    """The digests one check computed, in order: case name and SHA-256."""
    var names: List[String]
    var values: List[String]

    def __init__(out self):
        self.names = List[String]()
        self.values = List[String]()

    def put(mut self, name: String, value: String):
        self.names.append(name.copy())
        self.values.append(value.copy())


def _reference_path(name: String) -> String:
    return String(RELEASE_REFERENCES) + "/" + name + ".tsv"


def compare_with_reference(name: String, got: Digests, about: String) raises:
    """THE RECORDED REFERENCE (module note): every digest of `got` against tests/native/fixtures/release_references/
    <name>.tsv; in record mode (CPU column only) the file is written whole instead and every line printed. Raises naming
    the first differing digests and the count of those the file does not hold."""
    var path = _reference_path(name)
    if String(getenv(RELEASE_RECORD_ENV)) == "1":
        require(column_is_cpu(), "the reference of " + name + " is recorded on the CPU column only, not on the "
                + column_name() + " column (" + String(RELEASE_RECORD_ENV) + "=1)")
        var text = String("# ") + about + "\n# " + reference_kind() + "\n"
        text += "# recorded on the CPU column by " + String(RELEASE_RECORD_ENV) + "=1 (tests/native/release_common.mojo)\n"
        for i in range(len(got.names)):  # small-loop(a check's digests: a few hundred at most)
            text += got.names[i] + "\t" + got.values[i] + "\n"
            print("REFERENCE\t" + got.names[i] + "\t" + got.values[i])
        write_text(path, text)
        var home = path.copy()
        var keep = String(getenv("NC_CHECK_KEEP"))
        if keep.byte_length() > 0:
            # the copy that comes home: tools/ops/native_testsuite.sh `run` names this directory beside the check's
            # log, in the job's results (the checkout the check ran in stays on the box)
            if not isdir(keep):
                mkdir(keep, 0o755)
            home = keep + "/" + name + ".tsv"
            write_text(home, text)
        print("release reference " + path + " written: " + String(len(got.names)) + " digests; the copy to commit: "
              + home)
        # A RECORDING RUN IS NO PASS: nothing was compared, so the check ends red here, and the evidence table never
        # holds a passed row of a run that compared nothing (the committed file moves the check's key: its next run
        # compares; tools/ops/native_testsuite_cache.py DataIndex names this directory by RELEASE_REFERENCES)
        raise Error(name + ": RECORDED " + String(len(got.names)) + " digests into " + home + ", not compared: commit "
                    + "it as " + path + ", then run the check again without " + String(RELEASE_RECORD_ENV))
    var known_names = List[String]()
    var known_values = List[String]()
    if exists(path):
        var lines = text_lines(read_text(path))
        for i in range(len(lines)):  # small-loop(the reference's lines)
            if lines[i].startswith("#"):
                continue
            var cells = lines[i].split("\t")
            require(len(cells) == 2, path + ": a line is not <case><TAB><sha256>: " + lines[i])
            known_names.append(String(cells[0]))
            known_values.append(String(cells[1]))
    var differ = List[String]()
    var missing = 0
    for i in range(len(got.names)):  # small-loop(a check's digests)
        var at = -1
        for j in range(len(known_names)):  # small-loop(the reference's digests)
            if known_names[j] == got.names[i]:
                at = j
                break
        if at < 0:
            missing += 1
        elif known_values[at] != got.values[i]:
            differ.append(got.names[i] + " is " + got.values[i] + ", the reference " + known_values[at])
    var problem = String("")
    if len(differ) > 0:
        problem += String(len(differ)) + " digests differ from the CPU column's reference " + path + ": "
        for k in range(min(len(differ), 5)):  # small-loop(the first few named)
            problem += differ[k] + "; "
    if missing > 0:
        problem += String(missing) + " digests have no reference in " + path + " (record it on the CPU column: "
        problem += String(RELEASE_RECORD_ENV) + "=1, then commit the file)"
    require(problem.byte_length() == 0, name + ": " + problem)
    print("release reference " + path + ": " + String(len(got.names)) + " digests equal on the " + column_name()
          + " column (" + reference_kind() + ")")
