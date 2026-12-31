# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_hand_numbers.py, THE SLOT RULE over the per-site generic member store (audit of lane dedup-core,
2026-12-10): a family converted to core/member_store.mojo keeps its own row, and a change of its state's layout
without its name's V<n> and its version moving still fails; an unconverted store (its own SharedSlot) still fails
as before; a site whose name or version cannot be read is a problem, never a silent row."""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import check_hand_numbers as hn  # noqa: E402

STATE = ('struct FamSlot(Copyable, Movable, Defaultable):\n'
         '    var words: List[Float64]\n'
         '{extra}'
         '\n'
         '    def __init__(out self):\n'
         '        self.words = List[Float64]()\n'
         '\n'
         '\n'
         'comptime _STORE = MemberStore[FamSlot, "MojolearnFamMemberStoreV{v}", {v}, "fam", 256, 16777216]\n')

OLD = ('struct OldStore(Defaultable, Movable):\n'
       '    var count: Int\n'
       '{extra}'
       '\n'
       '    def __init__(out self):\n'
       '        self.count = 0\n'
       '\n'
       '\n'
       'comptime _OLD = SharedSlot[OldStore, "MojolearnOldStoreV{v}", {v}]\n')


def tree(tmp_path, fam_extra="", fam_v=1, old_extra="", old_v=1, site=None):
    src = tmp_path / "src"
    (src / "core").mkdir(parents=True, exist_ok=True)
    (src / "fam").mkdir(parents=True, exist_ok=True)
    (tmp_path / "tools" / "ops").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "src" / "core" / "member_store.mojo", src / "core" / "member_store.mojo")
    text = STATE.format(extra=fam_extra, v=fam_v)
    if site is not None:
        text = text.split("comptime _STORE")[0] + site + "\n"
    (src / "fam" / "fam_member.mojo").write_text(text)
    (src / "fam" / "old_member.mojo").write_text(OLD.format(extra=old_extra, v=old_v))


def check(tmp_path, record=False):
    files = hn.list_files(str(tmp_path))
    scans = [hn.scan_file(f) for f in files]
    by_name = hn.resolve_values(scans)
    slots = hn.collect_slots(str(tmp_path), scans, by_name)
    problems = []
    rows = hn.check_slots(str(tmp_path), slots, problems, record)
    if record:
        tsv = tmp_path / hn.SLOT_TSV
        tsv.write_text("".join(r[:-len("HEAD")] + "base\n" if r.endswith("\tHEAD") else r + "\n" for r in rows))
    return rows, problems


def test_converted_family_keeps_its_own_row(tmp_path):
    tree(tmp_path)
    rows, problems = check(tmp_path, record=True)
    assert problems == [], problems
    assert any(r.startswith("fam/fam_member.mojo\tMemberStoreTable[FamSlot]\tMojolearnFamMemberStoreV1\t1\t")
               for r in rows), rows
    assert any(r.startswith("fam/old_member.mojo\tOldStore\tMojolearnOldStoreV1\t1\t") for r in rows), rows


def test_a_state_change_without_its_bump_fails(tmp_path):
    tree(tmp_path)
    check(tmp_path, record=True)
    tree(tmp_path, fam_extra="    var added: Int\n")
    _rows, problems = check(tmp_path)
    assert any("MemberStoreTable[FamSlot]" in p and "name MojolearnFamMemberStoreV1 did not move" in p
               for p in problems), problems
    assert any("MemberStoreTable[FamSlot]" in p and "version (1) did not move" in p for p in problems), problems


def test_a_state_change_with_its_bump_passes(tmp_path):
    tree(tmp_path)
    check(tmp_path, record=True)
    tree(tmp_path, fam_extra="    var added: Int\n", fam_v=2)
    _rows, problems = check(tmp_path)
    assert problems == [], problems


def test_another_struct_whose_name_ends_a_private_one_moves_nothing(tmp_path):
    # regen102: OptimSlot holds HalfOptim, which holds `_Piece`; stats.sampling's new struct `Piece` changed its hash
    tree(tmp_path, fam_extra="    var pieces: List[_Piece]\n")
    check(tmp_path, record=True)
    (tmp_path / "src" / "fam" / "other.mojo").write_text(
        "struct Piece(Movable):\n    var low: Int\n\n    def __init__(out self):\n        self.low = 0\n")
    _rows, problems = check(tmp_path)
    assert problems == [], problems


def test_a_struct_named_as_a_generic_parameter_moves_nothing(tmp_path):
    # regen105: ForestExportRegistry's field names its parameter `Self.Model`; odr's generated struct `Model` changed its hash
    tree(tmp_path, fam_extra="    var held: List[Self.Model]\n")
    check(tmp_path, record=True)
    (tmp_path / "src" / "fam" / "other.mojo").write_text(
        "struct Model(Movable):\n    var low: Int\n\n    def __init__(out self):\n        self.low = 0\n")
    _rows, problems = check(tmp_path)
    assert problems == [], problems


def test_an_unconverted_store_still_fails_without_its_bump(tmp_path):
    tree(tmp_path)
    check(tmp_path, record=True)
    tree(tmp_path, old_extra="    var added: Int\n")
    _rows, problems = check(tmp_path)
    assert any("OldStore" in p and "did not move" in p for p in problems), problems
    assert not any("FamSlot" in p for p in problems), problems


def test_an_unreadable_site_name_is_a_problem(tmp_path):
    tree(tmp_path, site='comptime _STORE = MemberStore[FamSlot, name="MojolearnFamMemberStoreV1", version=1, '
                        'what="fam"]')
    _rows, problems = check(tmp_path)
    assert any("FamSlot" in p and "cannot be read" in p for p in problems), problems
